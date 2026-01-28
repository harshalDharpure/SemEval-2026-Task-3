#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create HTML-based heatmap visualizations from CSV data

This script reads CSV files and creates interactive HTML heatmaps
that can be opened in any web browser.
"""

import csv
import json
from pathlib import Path

def read_csv_data(csv_file):
    """Read CSV file and return data"""
    data = []
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append({
                'aspect': row['Aspect Category'],
                'count': int(row['Sample Count']),
                'valence_rmse': float(row['Valence RMSE']),
                'arousal_rmse': float(row['Arousal RMSE']),
                'avg_rmse': float(row['Average RMSE'])
            })
    return data

def create_html_heatmap(csv_file, output_html, metric='rmse'):
    """Create HTML heatmap from CSV data"""
    data = read_csv_data(csv_file)
    
    if not data:
        return False
    
    # Extract values for color scaling
    valence_values = [d['valence_rmse'] for d in data]
    arousal_values = [d['arousal_rmse'] for d in data]
    all_values = valence_values + arousal_values
    
    min_val = min(all_values)
    max_val = max(all_values)
    range_val = max_val - min_val if max_val > min_val else 1
    
    # Generate HTML
    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>Heatmap - {Path(csv_file).stem}</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            text-align: center;
            margin-bottom: 30px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
            padding: 12px;
            text-align: left;
            font-weight: bold;
        }}
        td {{
            padding: 10px;
            border: 1px solid #ddd;
        }}
        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        .aspect {{
            font-weight: bold;
            color: #333;
        }}
        .count {{
            text-align: center;
            color: #666;
        }}
        .heatmap-cell {{
            text-align: center;
            font-weight: bold;
            color: white;
            min-width: 100px;
        }}
        .legend {{
            margin: 20px 0;
            padding: 15px;
            background: #f0f0f0;
            border-radius: 5px;
        }}
        .legend-title {{
            font-weight: bold;
            margin-bottom: 10px;
        }}
        .legend-scale {{
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        .legend-color {{
            width: 30px;
            height: 20px;
            border: 1px solid #333;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Heatmap: {Path(csv_file).stem.replace('heatmap_', '').replace('_rmse', '').replace('_', ' ').title()}</h1>
        
        <div class="legend">
            <div class="legend-title">Color Scale (RMSE):</div>
            <div class="legend-scale">
                <span>Low ({min_val:.3f})</span>
                <div class="legend-color" style="background: linear-gradient(to right, #2ecc71, #f39c12, #e74c3c);"></div>
                <span>High ({max_val:.3f})</span>
            </div>
        </div>
        
        <table>
            <thead>
                <tr>
                    <th>Aspect Category</th>
                    <th>Sample Count</th>
                    <th>Valence RMSE</th>
                    <th>Arousal RMSE</th>
                    <th>Average RMSE</th>
                </tr>
            </thead>
            <tbody>
"""
    
    for row in data:
        # Calculate color intensity (0 = green, 1 = red)
        v_intensity = (row['valence_rmse'] - min_val) / range_val
        a_intensity = (row['arousal_rmse'] - min_val) / range_val
        avg_intensity = (row['avg_rmse'] - min_val) / range_val
        
        # RGB colors: green (low) to red (high)
        def get_color(intensity):
            if intensity < 0.5:
                # Green to yellow
                r = int(46 + (243 - 46) * (intensity * 2))
                g = int(204 + (156 - 204) * (intensity * 2))
                b = int(113 + (18 - 113) * (intensity * 2))
            else:
                # Yellow to red
                r = int(243 + (231 - 243) * ((intensity - 0.5) * 2))
                g = int(156 + (76 - 156) * ((intensity - 0.5) * 2))
                b = int(18 + (60 - 18) * ((intensity - 0.5) * 2))
            return f"rgb({r}, {g}, {b})"
        
        v_color = get_color(v_intensity)
        a_color = get_color(a_intensity)
        avg_color = get_color(avg_intensity)
        
        html_content += f"""
                <tr>
                    <td class="aspect">{row['aspect']}</td>
                    <td class="count">{row['count']}</td>
                    <td class="heatmap-cell" style="background-color: {v_color};">{row['valence_rmse']:.4f}</td>
                    <td class="heatmap-cell" style="background-color: {a_color};">{row['arousal_rmse']:.4f}</td>
                    <td class="heatmap-cell" style="background-color: {avg_color};">{row['avg_rmse']:.4f}</td>
                </tr>
"""
    
    html_content += """
            </tbody>
        </table>
    </div>
</body>
</html>
"""
    
    # Write HTML file
    with open(output_html, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return True

def main():
    csv_dir = Path("visualization/heatmaps_csv")
    html_dir = Path("visualization/heatmaps_html")
    html_dir.mkdir(parents=True, exist_ok=True)
    
    csv_files = list(csv_dir.glob("*.csv"))
    
    if not csv_files:
        print("❌ No CSV files found in visualization/heatmaps_csv/")
        print("   Run: python visualization/generate_all_heatmaps_csv.py")
        return
    
    print("="*90)
    print("CREATING HTML HEATMAPS FROM CSV FILES")
    print("="*90)
    print(f"\n📊 Found {len(csv_files)} CSV files")
    
    success_count = 0
    for csv_file in csv_files:
        html_file = html_dir / csv_file.name.replace('.csv', '.html')
        print(f"\n  Processing: {csv_file.name}...")
        
        try:
            if create_html_heatmap(csv_file, html_file):
                success_count += 1
                print(f"    ✅ Created: {html_file.name}")
            else:
                print(f"    ⚠️  No data in CSV file")
        except Exception as e:
            print(f"    ❌ Error: {e}")
    
    print(f"\n{'='*90}")
    print(f"✅ COMPLETE!")
    print(f"   Created {success_count} HTML heatmaps")
    print(f"   Location: {html_dir}")
    print(f"\n💡 Open HTML files in your web browser to view heatmaps!")
    print(f"{'='*90}")

if __name__ == "__main__":
    main()
