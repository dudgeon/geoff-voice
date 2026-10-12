#!/bin/bash
# Before every commit/push of this private repo: nothing over 95 MB (GitHub's limit is 100 MB without LFS), no training
# state, no tokens. Exit 1 with the reason if anything is wrong.
cd "$(dirname "$0")/.." || exit 1
bad=0
while IFS= read -r f; do
  [ -f "$f" ] || continue
  size=$(stat -f %z "$f")
  [ "$size" -gt $((95 * 1024 * 1024)) ] && { echo "check_repo: $f is $((size / 1048576)) MB (limit 95)"; bad=1; }
done < <(git ls-files)
git ls-files | grep -E '(^|/)(optimizer\.pth|\.env|id_rsa)' && { echo "check_repo: training state or secrets are tracked"; bad=1; }
git grep -n -I -E '(hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{30,}|BEGIN (RSA|OPENSSH) PRIVATE KEY)' -- . ':!tools/check_repo.sh' && { echo "check_repo: a token-looking string is tracked"; bad=1; }
[ $bad = 0 ] && echo "check_repo: ok ($(git ls-files | wc -l | tr -d ' ') files)"
exit $bad
