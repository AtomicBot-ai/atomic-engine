#!/bin/bash
set -euo pipefail
folder=$1
verify() {
  local file="$folder/strata-poly" details
  codesign --verify --strict "$file"
  details=$(codesign --display --verbose=4 "$file" 2>&1)
  grep -Fxq "TeamIdentifier=$APPLE_TEAM_ID" <<<"$details"
  grep -q '^Authority=Developer ID Application:' <<<"$details"
}
if [[ ${2:-} == --verify ]]; then verify; exit 0; fi
umask 077
keychain="$RUNNER_TEMP/atomic-signing.keychain-db"
p12="$RUNNER_TEMP/developer-id.p12"
trap 'rm -f "$p12"; security delete-keychain "$keychain" || true' EXIT
password=$(openssl rand -hex 32)
security create-keychain -p "$password" "$keychain"
security unlock-keychain -p "$password" "$keychain"
security set-keychain-settings -lut 7200 "$keychain"
printf '%s' "$APPLE_CERTIFICATE" | base64 -D > "$p12"
security import "$p12" -k "$keychain" -P "$APPLE_CERTIFICATE_PASSWORD" -T /usr/bin/codesign
security set-key-partition-list -S apple-tool:,apple: -s -k "$password" "$keychain" >/dev/null
identity=$(security find-identity -v -p codesigning "$keychain" | awk -v team="($APPLE_TEAM_ID)" '/Developer ID Application:/ && index($0,team) {print $2}')
[[ "$identity" =~ ^[0-9A-Fa-f]{40}$ ]]
codesign --force --keychain "$keychain" --sign "$identity" --timestamp --options runtime "$folder/strata-poly"
verify
