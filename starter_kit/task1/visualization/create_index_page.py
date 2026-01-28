#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create index page for all HTML heatmaps
"""

from pathlib import Path

def create_index_page(html_dir):
    """Create index page listing all heatmaps"""
    html_files = sorted(html_dir.glob("*.html"))
    
    if not html_files:
        return False
    
    html_content = """<!DOCTYPE html>
<html>
<head>
    <title>Heatmap Visualizations - Index</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        h1 {
            color: #333;
            text-align: center;
            margin-bottom: 10px;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
        }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }
        .heatmap-card {
            background: #f9f9f9;
            border: 1px solid #ddd;
            border-radius: 5px;
            padding: 15px;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        .heatmap-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0,0,0,0.2);
        }
        .heatmap-card a {
            text-decoration: none;
            color: #333;
        }
        .heatmap-title {
            font-weight: bold;
            font-size: 16px;
            margin-bottom: 5px;
            color: #2c3e50;
        }
        .heatmap-file {
            font-size: 12px;
            color: #7f8c8d;
            font-family: monospace;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Heatmap Visualizations</h1>
        <div class="subtitle">MSE/RMSE by Aspect Category</div>
        
        <div class="grid">
"""
    
    for html_file in html_files:
        # Parse filename to get language and domain
        name = html_file.stem.replace('heatmap_', '').replace('_rmse', '')
        parts = name.split('_')
        if len(parts) >= 2:
            lang = parts[0].upper()
            domain = parts[1].capitalize()
            title = f"{lang} - {domain}"
        else:
            title = name.replace('_', ' ').title()
        
        html_content += f"""
            <div class="heatmap-card">
                <a href="{html_file.name}">
                    <div class="heatmap-title">{title}</div>
                    <div class="heatmap-file">{html_file.name}</div>
                </a>
            </div>
"""
    
    html_content += """
        </div>
    </div>
</body>
</html>
"""
    
    index_file = html_dir / "index.html"
    with open(index_file, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return True

if __name__ == "__main__":
    html_dir = Path("visualization/heatmaps_html")
    if create_index_page(html_dir):
        print(f"✅ Created index page: {html_dir}/index.html")
    else:
        print("❌ No HTML files found")
