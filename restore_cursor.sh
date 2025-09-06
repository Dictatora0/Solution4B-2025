#!/bin/bash
set -e

# 1. 找到最新的 Cursor.app 备份
backup_dir=$(ls -dt /tmp/Cursor.app.backup_js_* 2>/dev/null | head -n 1)

if [ -z "$backup_dir" ]; then
  echo "[ERROR] ❌ 没有找到备份目录 (/tmp/Cursor.app.backup_js_*)"
  echo "提示: 如果系统重启过，/tmp/ 里的备份可能已经丢失，请重新下载安装 Cursor."
  exit 1
fi

echo "[INFO] 💾 使用备份: $backup_dir"

# 2. 关闭正在运行的 Cursor
if pgrep -x "Cursor" > /dev/null; then
  echo "[INFO] ⏹ 关闭 Cursor..."
  killall Cursor || true
fi

# 3. 删除现有的 Cursor.app
if [ -d "/Applications/Cursor.app" ]; then
  echo "[INFO] 🗑 删除现有的 /Applications/Cursor.app"
  rm -rf "/Applications/Cursor.app"
fi

# 4. 恢复备份
echo "[INFO] 🔄 恢复 Cursor.app..."
cp -R "$backup_dir" "/Applications/Cursor.app"

# 5. 完成
echo "[INFO] ✅ 恢复完成！请重新打开 Cursor 应用。"