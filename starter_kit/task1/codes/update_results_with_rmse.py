#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Update EXPANDED_EXPERIMENTS_RESULTS.md with calculated RMSE values.
"""

import json
import re
from pathlib import Path

SUMMARY_FILE = "experiments/all_rmse_summary.json"
RESULTS_FILE = "EXPANDED_EXPERIMENTS_RESULTS.md"


def load_rmse_summary():
    """Load the RMSE summary JSON."""
    with open(SUMMARY_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


def update_results_file(summary_data):
    """Update the results markdown file with RMSE values."""
    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Map experiment names to results
    results_map = {}
    for exp_name, data in summary_data.items():
        info = data['info']
        results = data['results']
        
        key = (info['exp_type'], info['model'], info['data_structure'], info['language'])
        by_lang = results.get('by_language', {})
        if by_lang:
            for lang, lang_data in by_lang.items():
                results_map[(info['exp_type'], info['model'], info['data_structure'], lang)] = {
                    'rmse_avg': lang_data.get('rmse_avg', float('nan')),
                    'rmse_valence': lang_data.get('rmse_valence', float('nan')),
                    'rmse_arousal': lang_data.get('rmse_arousal', float('nan'))
                }
    
    # Update Exp1 language-specific table
    exp1_pattern = r'(\|\s*base\s*\|\s*eng, jpn, rus, tat, ukr, zho\s*\|\s*✅\s*\*\*COMPLETE\*\*\s*\|)(.*?)(\|)'
    
    def replace_exp1_base(match):
        prefix = match.group(1)
        suffix = match.group(3)
        # Get RMSE values for each language
        rmse_values = []
        for lang in ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']:
            key = ('Exp1', 'base', 'language_specific', lang)
            if key in results_map:
                rmse = results_map[key]['rmse_avg']
                rmse_values.append(f" {rmse:.4f} " if not (isinstance(rmse, float) and (rmse != rmse)) else " - ")
            else:
                rmse_values.append(" - ")
        return prefix + "|".join(rmse_values) + suffix
    
    content = re.sub(exp1_pattern, replace_exp1_base, content)
    
    # Update detailed results sections
    lang_codes = {
        'eng': 'English (eng)',
        'jpn': 'Japanese (jpn)',
        'rus': 'Russian (rus)',
        'tat': 'Tatar (tat)',
        'ukr': 'Ukrainian (ukr)',
        'zho': 'Chinese (zho)'
    }
    
    for lang_code, lang_name in lang_codes.items():
        # Find the section for this language
        pattern = rf'(### {re.escape(lang_name)}.*?)(\n\n###|\n\n---|\Z)'
        
        def replace_lang_section(match):
            section = match.group(1)
            suffix = match.group(2)
            
            # Update Exp1 base language_specific
            exp1_pattern = r'(\|\s*Exp1\s*\|\s*base\s*\|\s*language_specific\s*\|\s*)(-)(\s*\|\s*✅\s*Complete\s*\|)'
            def replace_exp1(m):
                key = ('Exp1', 'base', 'language_specific', lang_code)
                if key in results_map:
                    rmse = results_map[key]['rmse_avg']
                    return m.group(1) + f" {rmse:.4f} " + m.group(3)
                return m.group(0)
            section = re.sub(exp1_pattern, replace_exp1, section)
            
            # Update Exp2 base language_specific
            exp2_pattern = r'(\|\s*Exp2\s*\|\s*base\s*\|\s*language_specific\s*\|\s*)(-)(\s*\|\s*✅\s*Complete\s*\|)'
            def replace_exp2(m):
                key = ('Exp2', 'base', 'language_specific', lang_code)
                if key in results_map:
                    rmse = results_map[key]['rmse_avg']
                    return m.group(1) + f" {rmse:.4f} " + m.group(3)
                return m.group(0)
            section = re.sub(exp2_pattern, replace_exp2, section)
            
            # Update Exp3 base language_specific
            exp3_pattern = r'(\|\s*Exp3\s*\|\s*base\s*\|\s*language_specific\s*\|\s*)(-)(\s*\|\s*🔄\s*Running\s*\|)'
            def replace_exp3(m):
                key = ('Exp3', 'base', 'language_specific', lang_code)
                if key in results_map:
                    rmse = results_map[key]['rmse_avg']
                    return m.group(1) + f" {rmse:.4f} " + m.group(3).replace('🔄 Running', '✅ Complete')
                return m.group(0)
            section = re.sub(exp3_pattern, replace_exp3, section)
            
            return section + suffix
        
        content = re.sub(pattern, replace_lang_section, content, flags=re.DOTALL)
    
    # Write updated content
    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✅ Updated {RESULTS_FILE}")


def main():
    print("Loading RMSE summary...")
    summary_data = load_rmse_summary()
    print(f"Found {len(summary_data)} experiments with RMSE values")
    
    print("\nUpdating results file...")
    update_results_file(summary_data)
    
    print("\n✅ Done!")


if __name__ == '__main__':
    main()
