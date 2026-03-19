#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build All Heatmap Visualizations

This script automatically:
1. Generates CSV files with aspect-level error data
2. Creates HTML heatmap visualizations
3. Creates an index page to view all heatmaps

No external dependencies required (except standard Python libraries).
"""

import subprocess
import sys
from pathlib import Path

def main():
    print("="*90)
    print("BUILDING ALL HEATMAP VISUALIZATIONS")
    print("="*90)
    
    # Step 1: Generate CSV files
    print("\n📊 Step 1: Generating CSV files...")
    print("-" * 90)
    csv_script = Path("visualization/generate_all_heatmaps_csv.py")
    if csv_script.exists():
        result = subprocess.run(
            [sys.executable, str(csv_script)],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            print("✅ CSV files generated successfully")
        else:
            print("⚠️  Some issues during CSV generation")
            print(result.stderr[:500])
    else:
        print("❌ CSV generation script not found")
        return
    
    # Step 2: Create HTML heatmaps
    print("\n🎨 Step 2: Creating HTML heatmaps...")
    print("-" * 90)
    html_script = Path("visualization/create_html_heatmaps.py")
    if html_script.exists():
        result = subprocess.run(
            [sys.executable, str(html_script)],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            print("✅ HTML heatmaps created successfully")
        else:
            print("⚠️  Some issues during HTML generation")
            print(result.stderr[:500])
    else:
        print("❌ HTML generation script not found")
        return
    
    # Step 3: Create index page
    print("\n📑 Step 3: Creating index page...")
    print("-" * 90)
    index_script = Path("visualization/create_index_page.py")
    if index_script.exists():
        result = subprocess.run(
            [sys.executable, str(index_script)],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            print("✅ Index page created successfully")
        else:
            print("⚠️  Some issues during index page generation")
    else:
        print("❌ Index page script not found")
    
    # Summary
    print("\n" + "="*90)
    print("✅ BUILD COMPLETE!")
    print("="*90)
    
    csv_dir = Path("visualization/heatmaps_csv")
    html_dir = Path("visualization/heatmaps_html")
    
    csv_count = len(list(csv_dir.glob("*.csv"))) if csv_dir.exists() else 0
    html_count = len(list(html_dir.glob("*.html"))) if html_dir.exists() else 0
    
    print(f"\n📊 Generated Files:")
    print(f"   - CSV files: {csv_count}")
    print(f"   - HTML heatmaps: {html_count}")
    print(f"\n📁 Locations:")
    print(f"   - CSV: {csv_dir}")
    print(f"   - HTML: {html_dir}")
    print(f"   - Index: {html_dir}/index.html")
    print(f"\n💡 To view heatmaps:")
    print(f"   Open {html_dir}/index.html in your web browser")
    print("="*90)

if __name__ == "__main__":
    main()
