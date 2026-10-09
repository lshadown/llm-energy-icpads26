set -e

MODE="${1:-status}"

case "$MODE" in
  prep)
    echo "=== Preparing macOS for measurement sweep ==="
    echo ""

    echo "[1/6] Disabling Spotlight indexing..."
    sudo mdutil -a -i off 2>&1 | grep -E "Indexing|disabled" || true

    echo "[2/6] Disabling Time Machine..."
    sudo tmutil disable 2>&1 || echo "  (Time Machine already off or not configured)"

    echo "[3/6] Killing Spotlight workers..."
    sudo pkill -f mds_stores 2>/dev/null || true
    sudo pkill -f mdworker 2>/dev/null || true
    sudo pkill -f mds 2>/dev/null || true

    echo "[4/6] Quitting common background apps..."
    for APP in "Slack" "Mail" "Calendar" "Music" "Messages" "Photos" "Dropbox" "OneDrive" "Microsoft Teams" "Discord" "Spotify"; do
      osascript -e "tell application \"$APP\" to quit" 2>/dev/null && echo "  - quit $APP" || true
    done

    echo "[5/6] Checking remaining high-CPU processes..."
    echo "  Top 10 CPU consumers:"
    top -l 1 -n 10 -o cpu | tail -11 | awk 'NR>1 {printf "    %s%%  %s\n", $3, $2}'

    echo ""
    echo "[6/6] Power info..."
    pmset -g batt | head -2

    echo ""
    echo "=== READY ==="
    echo "Now run: python scripts/run_mac.py --config configs/mac_sweep.json"
    echo ""
    echo "When done, restore with: ./scripts/prep_mac.sh restore"
    ;;

  restore)
    echo "=== Restoring macOS background services ==="
    echo "[1/2] Re-enabling Spotlight indexing..."
    sudo mdutil -a -i on 2>&1 | grep -E "Indexing|enabled" || true

    echo "[2/2] Re-enabling Time Machine..."
    sudo tmutil enable 2>&1 || true

    echo "Done. System back to normal."
    ;;

  status)
    echo "=== System status ==="
    echo ""
    echo "Spotlight: "
    sudo mdutil -as 2>&1 | head -5
    echo ""
    echo "Time Machine: "
    tmutil status 2>&1 | grep -E "Running|BackupPhase" || echo "  (no active backup)"
    echo ""
    echo "Top 5 CPU:"
    top -l 1 -n 5 -o cpu | tail -6
    echo ""
    echo "Power: $(pmset -g batt | head -1)"
    ;;

  *)
    echo "Usage: $0 {prep|restore|status}"
    echo "  prep    - Disable background processes for clean measurement"
    echo "  restore - Re-enable background processes after measurement"
    echo "  status  - Show current state of background services"
    exit 1
    ;;
esac