"""
Máy chủ trung gian tải video TikTok không logo – dùng yt-dlp, chạy trên Render (gói miễn phí).

/info?url=<link TikTok>         -> JSON thông tin video
/dl?url=<link TikTok>&q=hd|sd   -> tải file MP4 về máy (không lưu trên máy chủ, chỉ chuyển tiếp)

Chỉ nhận link tiktok.com và chỉ phục vụ trang web nằm trong ALLOWED_ORIGINS.
"""
import os
import re
import subprocess
import sys
import threading
import time
import collections
from urllib.parse import urlparse

from flask import Flask, Response, jsonify, request, stream_with_context
import yt_dlp

app = Flask(__name__)

ALLOWED = [o.strip() for o in os.environ.get(
    'ALLOWED_ORIGINS',
    'https://tienich.dynv6.net,https://www.tienich.dynv6.net,http://tienich.dynv6.net').split(',') if o.strip()]
TT_HOST = re.compile(r'^(www\.|m\.|vm\.|vt\.)?tiktok\.com$', re.I)
ANSI = re.compile(r'\x1b\[[0-9;]*m')

SEM_INFO = threading.BoundedSemaphore(4)
SEM_DL = threading.BoundedSemaphore(3)
HITS = collections.defaultdict(collections.deque)


class UserError(Exception):
    def __init__(self, msg, debug='', status=400):
        super().__init__(msg)
        self.msg, self.debug, self.status = msg, debug, status


def origin_of():
    o = request.headers.get('Origin')
    if o:
        return o
    ref = request.headers.get('Referer')
    if ref:
        p = urlparse(ref)
        if p.scheme and p.netloc:
            return p.scheme + '://' + p.netloc
    return ''


def limited(kind, limit, window=600):
    ip = (request.headers.get('X-Forwarded-For', '').split(',')[0].strip()) or request.remote_addr or '?'
    now = time.time()
    dq = HITS[(kind, ip)]
    while dq and now - dq[0] > window:
        dq.popleft()
    if len(dq) >= limit:
        return True
    dq.append(now)
    return False


def parse_url(raw):
    s = (raw or '').strip()
    if not s:
        raise UserError('Bạn chưa dán link TikTok.')
    if len(s) > 500:
        raise UserError('Link quá dài.')
    if not re.match(r'^https?://', s, re.I):
        s = 'https://' + s
    try:
        u = urlparse(s)
    except ValueError:
        raise UserError('Link không hợp lệ.')
    if u.scheme not in ('http', 'https') or not u.hostname or not TT_HOST.match(u.hostname):
        raise UserError('Đây không phải link TikTok. Hãy dán link dạng tiktok.com hoặc vm.tiktok.com.')
    return u.geturl()


def clean_err(e):
    return ANSI.sub('', str(e)).replace('\n', ' ').strip()[:300]


def extract(url):
    opts = {'quiet': True, 'no_warnings': True, 'noplaylist': True, 'skip_download': True,
            'socket_timeout': 20, 'retries': 1}
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def is_h264(f):
    c = str(f.get('vcodec') or '').lower()
    return 1 if ('h264' in c or 'avc' in c) else 0


def pick_formats(info):
    """Trả về (bản thường, bản cao). Bỏ qua bản có logo (format 'download')."""
    cand = []
    for f in info.get('formats') or []:
        if f.get('vcodec') == 'none' or not f.get('format_id'):
            continue
        note = str(f.get('format_note') or '').lower()
        if f.get('format_id') == 'download' or 'watermark' in note:
            continue
        cand.append(f)
    if not cand:
        return None, None

    def key(f):
        return (is_h264(f), f.get('height') or 0, f.get('tbr') or 0)
    hd = max(cand, key=key)
    lower = [f for f in cand if is_h264(f) == is_h264(hd) and (f.get('height') or 0) < (hd.get('height') or 0)]
    sd = max(lower, key=key) if lower else hd
    return sd, hd


def get_info(url):
    try:
        info = extract(url)
    except Exception as e:  # yt-dlp ném nhiều loại lỗi
        msg = clean_err(e)
        low = msg.lower()
        if 'private' in low or 'unavailable' in low or 'removed' in low or 'not available' in low:
            raise UserError('Video này riêng tư, đã bị xóa hoặc không có sẵn.', msg)
        if 'blocked' in low or 'ip address' in low or '403' in low:
            raise UserError('TikTok đang chặn máy chủ này, hãy thử lại sau.', msg)
        raise UserError('Không lấy được video này. Hãy thử lại sau ít phút.', msg)
    if not info or info.get('_type') == 'playlist':
        raise UserError('Đây không phải video (có thể là bài đăng ảnh). Công cụ chỉ hỗ trợ video.')
    sd, hd = pick_formats(info)
    if not hd:
        raise UserError('Không tìm thấy bản video không logo cho link này.',
                        'formats=' + ','.join(str(f.get('format_id')) for f in info.get('formats') or [])[:200])
    return info, sd, hd


def https_only(u):
    return u if isinstance(u, str) and u.startswith('https://') else ''


def build_cmd(format_id, url):
    return [sys.executable, '-m', 'yt_dlp', '-f', str(format_id), '-o', '-', '--quiet', '--no-warnings',
            '--no-part', '--no-playlist', '--no-cache-dir', '--socket-timeout', '20', url]


def err_json(e):
    return jsonify({'ok': False, 'error': e.msg, 'debug': e.debug}), e.status


@app.before_request
def guard():
    if request.method == 'OPTIONS':
        return Response(status=204)
    if request.path == '/':
        return None
    if origin_of() not in ALLOWED:
        return jsonify({'ok': False, 'error': 'Không được phép truy cập từ trang này.'}), 403
    return None


@app.after_request
def cors(resp):
    o = origin_of()
    if o in ALLOWED:
        resp.headers['Access-Control-Allow-Origin'] = o
        resp.headers['Vary'] = 'Origin'
        resp.headers['Access-Control-Allow-Methods'] = 'GET, OPTIONS'
        resp.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    resp.headers['Cache-Control'] = 'no-store'
    return resp


@app.route('/')
def root():
    return jsonify({'ok': True, 'service': 'tiktok-dl', 'yt_dlp': getattr(yt_dlp.version, '__version__', '?')})


@app.route('/info')
def info_route():
    if limited('info', 40):
        return jsonify({'ok': False, 'error': 'Bạn thao tác quá nhanh, hãy thử lại sau vài phút.'}), 429
    if not SEM_INFO.acquire(blocking=False):
        return jsonify({'ok': False, 'error': 'Máy chủ đang bận, hãy thử lại sau ít giây.'}), 429
    try:
        url = parse_url(request.args.get('url'))
        info, sd, hd = get_info(url)
        dur = info.get('duration') or 0
        return jsonify({
            'ok': True,
            'id': str(info.get('id') or ''),
            'title': str(info.get('title') or info.get('description') or '')[:300],
            'author': str(info.get('uploader') or info.get('uploader_id') or info.get('creator') or ''),
            'cover': https_only(info.get('thumbnail')),
            'duration': int(dur),
            'hasHd': sd is not hd and sd.get('format_id') != hd.get('format_id'),
        })
    except UserError as e:
        return err_json(e)
    except Exception as e:
        return jsonify({'ok': False, 'error': 'Lỗi máy chủ, hãy thử lại sau.', 'debug': clean_err(e)}), 500
    finally:
        SEM_INFO.release()


@app.route('/dl')
def dl_route():
    if limited('dl', 20):
        return jsonify({'ok': False, 'error': 'Bạn tải quá nhiều, hãy thử lại sau vài phút.'}), 429
    if not SEM_DL.acquire(blocking=False):
        return jsonify({'ok': False, 'error': 'Máy chủ đang bận, hãy thử lại sau ít giây.'}), 429
    released = {'v': False}

    def release():
        if not released['v']:
            released['v'] = True
            SEM_DL.release()
    try:
        url = parse_url(request.args.get('url'))
        info, sd, hd = get_info(url)
        fmt = hd if request.args.get('q') == 'hd' else sd
        proc = subprocess.Popen(build_cmd(fmt['format_id'], url), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        first = proc.stdout.read(65536)
        if not first:
            err = clean_err(proc.stderr.read().decode('utf-8', 'replace'))
            proc.wait()
            release()
            return jsonify({'ok': False, 'error': 'Không tải được file video. Hãy thử lại sau ít phút.', 'debug': err}), 400

        def gen():
            try:
                yield first
                while True:
                    chunk = proc.stdout.read(65536)
                    if not chunk:
                        break
                    yield chunk
            finally:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.stdout.close()
                    proc.stderr.close()
                except Exception:
                    pass
                release()

        vid = re.sub(r'[^0-9A-Za-z_-]', '', str(info.get('id') or 'video')) or 'video'
        headers = {'Content-Type': 'video/mp4', 'Content-Disposition': 'attachment; filename="tiktok-%s.mp4"' % vid}
        if fmt.get('filesize'):
            headers['Content-Length'] = str(int(fmt['filesize']))
        return Response(stream_with_context(gen()), headers=headers)
    except UserError as e:
        release()
        return err_json(e)
    except Exception as e:
        release()
        return jsonify({'ok': False, 'error': 'Lỗi máy chủ, hãy thử lại sau.', 'debug': clean_err(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 8080)))
