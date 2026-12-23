#!/bin/sh
# Takes the picture of one phone (or any IP camera) and publishes it under the
# camera's code. MediaMTX starts it for every cam-phone* path (mediamtx.yml).
#
# The addresses are in phones.txt next to this file. The file is read again on
# every attempt, so a new address works in a few seconds without a restart.
# Phone off or out of reach: the camera is offline, the script keeps trying.
set -f
trap 'exit 0' INT TERM

LIST="${PHONES_FILE:-/phones/phones.txt}"
TARGET="rtsp://localhost:${RTSP_PORT:-8554}/$MTX_PATH"

# All addresses of this camera: "<code> <address> [<address> ...]", # = comment.
addresses() {
  [ -f "$LIST" ] || return 0
  sed 's/\r$//; s/#.*//' "$LIST" | awk -v c="$MTX_PATH" '$1 == c { for (i = 2; i <= NF; i++) print $i }'
}

# Same H.264 as the demo cameras: baseline, no B-frames, a key frame a second.
publish() {
  case "$1" in
    rtsp://*) set -- -rtsp_transport tcp -allowed_media_types video -timeout 5000000 -i "$1" ;;
    # MJPEG carries no time stamps: take the clock, or the picture falls behind.
    *) set -- -rw_timeout 5000000 -use_wallclock_as_timestamps 1 -i "$1" ;;
  esac
  ffmpeg -hide_banner -loglevel error -nostdin -fflags nobuffer -threads 1 "$@" \
    -an -vf "fps=15,scale=w='if(gte(iw,ih),1280,-2)':h='if(gte(iw,ih),-2,1280)'" \
    -c:v libx264 -preset ultrafast -tune zerolatency -profile:v baseline -pix_fmt yuv420p \
    -g 15 -bf 0 -f rtsp -rtsp_transport tcp "$TARGET"
}

while :; do
  for address in $(addresses); do
    case "$address" in
      *://*) urls="$address" ;;
      # A bare address: the "IP Webcam" app, H.264 first, then MJPEG.
      *:*) urls="rtsp://$address/h264_ulaw.sdp http://$address/video" ;;
      *) urls="rtsp://$address:8080/h264_ulaw.sdp http://$address:8080/video" ;;
    esac
    # Is anyone there? Cheaper than starting ffmpeg for a phone that is off.
    hostport=$(echo "${urls%% *}" | sed 's|^[a-z]*://||; s|/.*||; s|.*@||')
    port="${hostport##*:}"
    [ "$port" = "$hostport" ] && case "$urls" in rtsp*) port=554 ;; *) port=80 ;; esac
    nc -z -w 2 "${hostport%%:*}" "$port" 2>/dev/null || continue
    for url in $urls; do
      started=$(date +%s)
      echo "$MTX_PATH: connecting to $(echo "$url" | sed 's|//.*@|//|')"
      publish "$url"
      # It worked and then stopped: start again from the first address.
      [ $(($(date +%s) - started)) -ge 15 ] && break 2
    done
  done
  sleep 3
done
