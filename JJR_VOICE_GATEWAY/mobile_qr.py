"""Generate exhibition QR artifacts, optionally with a per-launch access token."""
import base64
from datetime import datetime
import html
import io
from pathlib import Path
import re


def create_mobile_qr(origin: str, folder: Path, token: str | None = None) -> Path:
    if not re.fullmatch(r'https://[a-z0-9-]+\.trycloudflare\.com', origin):
        raise ValueError('QR에는 현재 게이트웨이의 HTTPS 주소만 사용할 수 있습니다.')
    if token is not None and not re.fullmatch(r'[A-Za-z0-9_-]{43}', token):
        raise ValueError('올바른 QR 접속 토큰이 아닙니다.')
    # Fragments are not sent in HTTP URLs or Referer headers. The page exchanges
    # this token in a POST body, then retains only an HttpOnly session cookie.
    target = origin + '/#join=' + token if token else origin
    instructions = '휴대폰 카메라로 QR 스캔 → 바로 접속 → 음성 명령' if token else '휴대폰 카메라로 QR 스캔 → 사이트 비밀번호 입력 → 음성 명령'
    try:
        import qrcode
    except ImportError as exc:
        raise RuntimeError('QR 생성 라이브러리(qrcode)가 없습니다. requirements-desktop.txt를 설치하세요.') from exc
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=12, border=4)
    qr.add_data(target)
    qr.make(fit=True)
    image = qr.make_image(fill_color='black', back_color='white')
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    png = buffer.getvalue()
    data_url = 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / '접속_QR.png').write_bytes(png)
    timestamp = html.escape(datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z'))
    page = f'''<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>JJR · 모바일 QR</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#151515;color:#eeeae7;font:16px/1.7 system-ui,sans-serif}}
main{{max-width:720px;margin:32px auto;padding:28px;text-align:center;border-top:4px solid #e34337}}
.label{{color:#ff8577;font-size:12px;letter-spacing:3px}}h1{{font-size:clamp(28px,5vw,42px);line-height:1.3}}
img{{display:block;width:min(100%,480px);height:auto;margin:28px auto;background:white}}
a{{color:#ffb1a6;overflow-wrap:anywhere}}.save{{display:inline-block;margin:20px;padding:12px 24px;background:#e34337;color:white;text-decoration:none}}
small{{display:block;color:#aaa}}@media print{{body{{background:white;color:black}}main{{margin:0;border-color:black}}.save{{display:none}}small,a{{color:black}}}}
</style><main><p class="label">JJR ROBOTICS LAB / MOBILE</p><h1>스캔하고<br>로봇에게 말해 보세요.</h1>
<p>{instructions}</p>
<img src="{data_url}" alt="모바일 음성 명령 페이지 접속 QR">
<p><a href="{target}">{origin}</a></p>
<a class="save" href="{data_url}" download="JJR_접속_QR.png">QR 이미지 저장</a>
<small>생성: {timestamp}</small><small>QR을 가진 사람은 누구나 접속할 수 있습니다. 서버가 켜져 있을 때만 이용할 수 있습니다.<br>재실행하면 주소와 접속 토큰이 달라집니다. 전시 화면과 인쇄한 QR을 새것으로 교체하세요.</small>
</main></html>'''
    path = folder / '모바일_QR.html'
    path.write_text(page, encoding='utf-8')
    return path
