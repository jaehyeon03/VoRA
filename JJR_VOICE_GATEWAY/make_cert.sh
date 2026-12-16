#!/usr/bin/env bash
set -euo pipefail

LAN_IP="${1:-}"
if [[ ! "$LAN_IP" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "사용법: ./make_cert.sh <이 컴퓨터의 LAN IPv4 주소>" >&2
  exit 1
fi

CERT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/certs"
if [[ -e "$CERT_DIR/ca.key" && ! -f "$CERT_DIR/ca.crt" || ! -e "$CERT_DIR/ca.key" && -e "$CERT_DIR/ca.crt" ]]; then
  echo "CA 인증서·키 중 하나가 없어 안전하게 갱신할 수 없습니다: $CERT_DIR" >&2
  exit 1
fi
if [[ ! -e "$CERT_DIR/ca.key" && ( -e "$CERT_DIR/server.key" || -e "$CERT_DIR/server.crt" ) ]]; then
  echo "기존 서버 인증서는 있지만 CA 키가 없어 iPad 신뢰를 유지할 수 없습니다: $CERT_DIR" >&2
  exit 1
fi
mkdir -m 700 -p "$CERT_DIR"
umask 077
if [[ ! -e "$CERT_DIR/ca.key" ]]; then
  openssl req -x509 -newkey rsa:3072 -nodes -sha256 -days 3650 \
    -keyout "$CERT_DIR/ca.key" -out "$CERT_DIR/ca.crt" \
    -subj "/CN=JJR Voice Local CA" \
    -addext "basicConstraints=critical,CA:TRUE" \
    -addext "keyUsage=critical,keyCertSign,cRLSign" >/dev/null 2>&1
fi
WORK_DIR="$(mktemp -d "$CERT_DIR/.server.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT
openssl req -new -newkey rsa:3072 -nodes -sha256 \
  -keyout "$WORK_DIR/server.key" -out "$WORK_DIR/server.csr" \
  -subj "/CN=$LAN_IP" >/dev/null 2>&1
cat > "$WORK_DIR/server.ext" <<EOF
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=IP:$LAN_IP
EOF
openssl x509 -req -in "$WORK_DIR/server.csr" -CA "$CERT_DIR/ca.crt" \
  -CAkey "$CERT_DIR/ca.key" -CAcreateserial -days 825 -sha256 \
  -extfile "$WORK_DIR/server.ext" -out "$WORK_DIR/server.crt" >/dev/null 2>&1
mv "$WORK_DIR/server.key" "$CERT_DIR/server.key"
mv "$WORK_DIR/server.crt" "$CERT_DIR/server.crt"
echo "서버 인증서 생성 완료: $CERT_DIR/server.crt"
echo "iPad에 설치할 공개 CA 인증서: $CERT_DIR/ca.crt"
echo "접속 주소: https://$LAN_IP:8443"
