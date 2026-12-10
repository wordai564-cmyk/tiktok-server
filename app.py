"""
Máy chủ trung gian tải video TikTok không logo – dùng yt-dlp, chạy trên Render (gói miễn phí).

/info?url=<link TikTok>         -> JSON thông tin video
/dl?url=<link TikTok>&q=hd|sd   -> tải file MP4 về máy (không lưu trên máy chủ, chỉ chuyển tiếp)
POST /ocr (ảnh)                 -> nhận dạng chữ + công thức bằng AI Gemini (gói miễn phí), cần biến GEMINI_API_KEY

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

from prompts import PROMPT_OCR, PROMPT_BOXES

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 6 * 1024 * 1024

ALLOWED = [o.strip() for o in os.environ.get(
    'ALLOWED_ORIGINS',
    'https://tienich.dynv6.net,https://www.tienich.dynv6.net,http://tienich.dynv6.net').split(',') if o.strip()]
TT_HOST = re.compile(r'^(www\.|m\.|vm\.|vt\.)?tiktok\.com$', re.I)
ANSI = re.compile(r'\x1b\[[0-9;]*m')

SEM_INFO = threading.BoundedSemaphore(4)
SEM_DL = threading.BoundedSemaphore(3)
SEM_OCR = threading.BoundedSemaphore(3)
# Các model thử lần lượt: nếu model đầu hết lượt miễn phí hoặc không còn thì dùng model kế tiếp
GEMINI_MODELS = [m.strip() for m in os.environ.get(
    'GEMINI_MODELS', 'gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite').split(',') if m.strip()]
GEMINI_URL = 'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
OCR_DAILY_LIMIT = int(os.environ.get('OCR_DAILY_LIMIT', '150'))   # tổng số ảnh mỗi ngày
OCR_IP_LIMIT = int(os.environ.get('OCR_IP_LIMIT', '12'))          # số ảnh mỗi IP trong 10 phút
OCR_MAX_BYTES = 3_600_000
DAY = {'d': '', 'n': 0}
DAY_LOCK = threading.Lock()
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
        resp.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
        resp.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    resp.headers['Cache-Control'] = 'no-store'
    return resp


@app.route('/')
def root():
    return jsonify({'ok': True, 'service': 'tiktok-dl', 'yt_dlp': getattr(yt_dlp.version, '__version__', '?'),
                    'ocr': {'ready': bool(os.environ.get('GEMINI_API_KEY', '').strip()), 'models': GEMINI_MODELS,
                            'used_today': DAY['n'], 'daily_limit': OCR_DAILY_LIMIT}})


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


# ---------------------------------------------------------------- Nhận dạng chữ (OCR) bằng AI Gemini
class OcrError(Exception):
    def __init__(self, code, msg, status=400, detail=''):
        super().__init__(msg)
        self.code, self.msg, self.status, self.detail = code, msg, status, detail


def sniff_media_type(data):
    if data[:3] == b'\xff\xd8\xff':
        return 'image/jpeg'
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return 'image/png'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return 'image/webp'
    return None


def day_quota_take():
    """Giới hạn số ảnh mỗi ngày (giờ Việt Nam). Trả về False nếu đã hết."""
    today = time.strftime('%Y-%m-%d', time.gmtime(time.time() + 7 * 3600))
    with DAY_LOCK:
        if DAY['d'] != today:
            DAY['d'], DAY['n'] = today, 0
        if DAY['n'] >= OCR_DAILY_LIMIT:
            return False
        DAY['n'] += 1
        return True


def day_quota_refund():
    with DAY_LOCK:
        if DAY['n'] > 0:
            DAY['n'] -= 1


def gemini_post(model, key, body):
    import requests
    return requests.post(GEMINI_URL.format(model=model), json=body, timeout=120,
                         headers={'x-goog-api-key': key, 'Content-Type': 'application/json'})


def err_message(resp):
    try:
        return str(resp.json().get('error', {}).get('message', ''))[:200]
    except Exception:
        return resp.text[:200]


def call_gemini(image_bytes, media_type, prompt, max_tokens):
    import base64
    key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not key:
        raise OcrError('server_error', 'Chức năng nhận dạng chưa được cấu hình trên máy chủ.', 503, 'missing-key')
    b64 = base64.b64encode(image_bytes).decode('ascii')
    last = OcrError('server_error', 'Dịch vụ AI gặp sự cố, hãy thử lại sau.', 502, 'no-model')
    for model in GEMINI_MODELS:
        for low_think in (True, False):
            gen = {'maxOutputTokens': max_tokens}
            if low_think:
                gen['thinkingConfig'] = {'thinkingLevel': 'low'}
            body = {'contents': [{'role': 'user', 'parts': [
                {'inlineData': {'mimeType': media_type, 'data': b64}}, {'text': prompt}]}],
                'generationConfig': gen}
            try:
                r = gemini_post(model, key, body)
            except Exception as e:
                last = OcrError('server_error', 'Không kết nối được dịch vụ AI, hãy thử lại sau.', 502,
                                'conn:' + type(e).__name__)
                break
            st = r.status_code
            if st == 400 and low_think and 'thinking' in err_message(r).lower():
                continue                      # model này không nhận cấu hình suy nghĩ -> thử lại không có
            if st == 200:
                return parse_gemini(r.json(), model)
            msg = err_message(r)
            if st in (401, 403):
                raise OcrError('server_error', 'Khóa API của máy chủ không hợp lệ hoặc không có quyền.', 503,
                               'gemini-%s' % st)
            if st == 400:
                raise OcrError('image_rejected', 'Ảnh không đọc được hoặc quá lớn.', 400, 'gemini-400:' + msg[:60])
            if st == 429:
                last = OcrError('rate_limited', 'AI miễn phí đang hết lượt trong lúc này, hãy thử lại sau ít phút.',
                                429, 'gemini-429:%s' % model)
            else:
                last = OcrError('server_error', 'Dịch vụ AI gặp sự cố, hãy thử lại sau.', 502,
                                'gemini-%s:%s' % (st, model))
            break                             # thử model kế tiếp (404, 429, 5xx)
    raise last


def parse_gemini(j, model):
    fb = (j.get('promptFeedback') or {}).get('blockReason')
    if fb:
        raise OcrError('refused', 'AI không thể đọc nội dung của ảnh này.', 400, 'blocked:' + str(fb))
    cands = j.get('candidates') or []
    parts = ((cands[0].get('content') or {}).get('parts') or []) if cands else []
    text = ''.join(p.get('text', '') for p in parts if not p.get('thought')).strip()
    reason = (cands[0].get('finishReason') if cands else '') or ''
    if not text:
        if reason in ('SAFETY', 'RECITATION', 'PROHIBITED_CONTENT', 'BLOCKLIST'):
            raise OcrError('refused', 'AI không thể chép lại nội dung của ảnh này.', 400, 'finish:' + reason)
        raise OcrError('empty_completion', 'Không nhận dạng được chữ trong ảnh.', 400, 'empty:' + model)
    return text


@app.route('/ocr', methods=['POST'])
def ocr_route():
    def fail(code, msg, status=400, detail=''):
        return jsonify({'ok': False, 'code': code, 'error': msg, 'detail': detail}), status
    if limited('ocr', OCR_IP_LIMIT):
        return fail('rate_limited', 'Bạn gửi quá nhiều ảnh, hãy thử lại sau vài phút.', 429)
    f = request.files.get('image')
    data = f.read(OCR_MAX_BYTES + 1) if f else b''
    if not data:
        return fail('image_rejected', 'Không nhận được ảnh.')
    if len(data) > OCR_MAX_BYTES:
        return fail('image_rejected', 'Ảnh quá lớn.', 413)
    media = sniff_media_type(data)
    if not media:
        return fail('image_rejected', 'Chỉ hỗ trợ ảnh JPG, PNG hoặc WebP.')
    kind = request.form.get('kind', 'ocr')
    if kind == 'boxes':
        try:
            n = max(1, min(12, int(request.form.get('n', '1'))))
        except ValueError:
            n = 1
        prompt, max_tokens = PROMPT_BOXES.replace('{n}', str(n)), 1000
    elif kind == 'ocr':
        prompt, max_tokens = PROMPT_OCR, 8000
    else:
        return fail('image_rejected', 'Yêu cầu không hợp lệ.')
    if not day_quota_take():
        return fail('daily_limit', 'Hôm nay máy chủ đã hết lượt nhận dạng, vui lòng quay lại vào ngày mai.', 429)
    if not SEM_OCR.acquire(blocking=False):
        day_quota_refund()
        return fail('busy', 'Máy chủ đang bận, hãy thử lại sau ít giây.', 429)
    try:
        return jsonify({'ok': True, 'text': call_gemini(data, media, prompt, max_tokens)})
    except OcrError as e:
        day_quota_refund()
        return fail(e.code, e.msg, e.status, e.detail)
    except Exception as e:
        day_quota_refund()
        return fail('server_error', 'Lỗi máy chủ, hãy thử lại sau.', 500, clean_err(e)[:120])
    finally:
        SEM_OCR.release()


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 8080)))
