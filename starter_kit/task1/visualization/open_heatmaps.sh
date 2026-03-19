#!/bin/bash
# Simple script to open heatmap visualizations

HEATMAP_DIR="visualization/heatmaps_html"
INDEX_FILE="$HEATMAP_DIR/index.html"

echo "=" | head -c 90 && echo ""
echo "Opening Heatmap Visualizations"
echo "=" | head -c 90 && echo ""

if [ ! -f "$INDEX_FILE" ]; then
    echo "❌ Index file not found: $INDEX_FILE"
    echo "   Run: python3 visualization/build_all_heatmaps.py"
    exit 1
fi

# Try different methods to open the file
if command -v xdg-open &> /dev/null; then
    echo "🌐 Opening in default browser..."
    xdg-open "$INDEX_FILE" 2>/dev/null &
    echo "✅ Opened: $INDEX_FILE"
elif command -v firefox &> /dev/null; then
    echo "🌐 Opening in Firefox..."
    firefox "$INDEX_FILE" 2>/dev/null &
    echo "✅ Opened: $INDEX_FILE"
elif command -v google-chrome &> /dev/null; then
    echo "🌐 Opening in Chrome..."
    google-chrome "$INDEX_FILE" 2>/dev/null &
    echo "✅ Opened: $INDEX_FILE"
elif command -v chromium-browser &> /dev/null; then
    echo "🌐 Opening in Chromium..."
    chromium-browser "$INDEX_FILE" 2>/dev/null &
    echo "✅ Opened: $INDEX_FILE"
else
    echo "⚠️  No browser found. Starting local web server..."
    echo ""
    echo "📡 Starting web server on port 8000..."
    echo "   Open in browser: http://localhost:8000/index.html"
    echo "   Press Ctrl+C to stop the server"
    echo ""
    cd "$HEATMAP_DIR" && python3 -m http.server 8000
fi
