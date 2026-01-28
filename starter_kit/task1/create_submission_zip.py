#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create submission zip file for SemEval-2026-Task-3

Organizes prediction files into proper folder structure and creates zip file.
"""

import os
import json
import shutil
import zipfile
from pathlib import Path
from typing import List, Dict

def verify_prediction_format(file_path: str, subtask: int) -> bool:
    """Verify prediction file format matches submission requirements"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    
                    # Check required fields
                    if 'ID' not in record:
                        print(f"  ❌ Line {line_num}: Missing 'ID' field")
                        return False
                    
                    # Check subtask-specific format
                    if subtask == 1:
                        if 'Aspect_VA' not in record:
                            print(f"  ❌ Line {line_num}: Missing 'Aspect_VA' field (Subtask 1)")
                            return False
                        for item in record.get('Aspect_VA', []):
                            if 'Aspect' not in item or 'VA' not in item:
                                print(f"  ❌ Line {line_num}: Invalid Aspect_VA item")
                                return False
                            # Verify VA format
                            va_str = item.get('VA', '')
                            if '#' not in va_str:
                                print(f"  ❌ Line {line_num}: Invalid VA format (should be 'V#A')")
                                return False
                            try:
                                v, a = map(float, va_str.split('#'))
                                if not (1.0 <= v <= 9.0) or not (1.0 <= a <= 9.0):
                                    print(f"  ⚠️  Line {line_num}: VA values out of range [1.0, 9.0]")
                                # Check decimal places
                                v_str, a_str = va_str.split('#')
                                if '.' in v_str and len(v_str.split('.')[1]) > 2:
                                    print(f"  ⚠️  Line {line_num}: Valence has more than 2 decimal places")
                                if '.' in a_str and len(a_str.split('.')[1]) > 2:
                                    print(f"  ⚠️  Line {line_num}: Arousal has more than 2 decimal places")
                            except ValueError:
                                print(f"  ❌ Line {line_num}: Invalid VA values (not numeric)")
                                return False
                    
                    elif subtask == 2:
                        if 'Triplet' not in record:
                            print(f"  ❌ Line {line_num}: Missing 'Triplet' field (Subtask 2)")
                            return False
                        for item in record.get('Triplet', []):
                            if 'Aspect' not in item or 'Opinion' not in item or 'VA' not in item:
                                print(f"  ❌ Line {line_num}: Invalid Triplet item")
                                return False
                    
                    elif subtask == 3:
                        if 'Quadruplet' not in record:
                            print(f"  ❌ Line {line_num}: Missing 'Quadruplet' field (Subtask 3)")
                            return False
                        for item in record.get('Quadruplet', []):
                            if 'Aspect' not in item or 'Category' not in item or 'Opinion' not in item or 'VA' not in item:
                                print(f"  ❌ Line {line_num}: Invalid Quadruplet item")
                                return False
                            # Check category format
                            category = item.get('Category', '')
                            if '#' not in category:
                                print(f"  ❌ Line {line_num}: Category should be 'ENTITY#ATTRIBUTE'")
                                return False
                            if category != category.upper():
                                print(f"  ⚠️  Line {line_num}: Category should be UPPERCASE")
                
                except json.JSONDecodeError as e:
                    print(f"  ❌ Line {line_num}: Invalid JSON - {e}")
                    return False
        
        return True
    
    except Exception as e:
        print(f"  ❌ Error reading file: {e}")
        return False

def find_prediction_files(submission_dir: str) -> Dict[int, List[str]]:
    """Find all prediction files organized by subtask"""
    subtasks = {}
    
    submission_path = Path(submission_dir)
    if not submission_path.exists():
        print(f"❌ Submission directory not found: {submission_dir}")
        return subtasks
    
    # Look for subtask_X folders
    for subtask_dir in sorted(submission_path.glob("subtask_*")):
        if not subtask_dir.is_dir():
            continue
        
        # Extract subtask number
        try:
            subtask_num = int(subtask_dir.name.split('_')[1])
        except (ValueError, IndexError):
            continue
        
        # Find all pred_*.jsonl files
        pred_files = sorted(subtask_dir.glob("pred_*.jsonl"))
        if pred_files:
            subtasks[subtask_num] = [str(f) for f in pred_files]
            print(f"  Found {len(pred_files)} files in {subtask_dir.name}/")
    
    return subtasks

def create_submission_zip(submission_dir: str, output_zip: str):
    """Create submission zip file with proper structure"""
    
    print(f"\n{'='*90}")
    print("Creating Submission Zip File")
    print(f"{'='*90}\n")
    
    # Find all prediction files
    subtasks = find_prediction_files(submission_dir)
    
    if not subtasks:
        print("❌ No prediction files found!")
        return False
    
    # Verify all files
    print("\n📋 Verifying prediction files...")
    all_valid = True
    for subtask_num, files in sorted(subtasks.items()):
        print(f"\n  Subtask {subtask_num}:")
        for file_path in files:
            filename = os.path.basename(file_path)
            print(f"    Checking {filename}...", end=" ")
            if verify_prediction_format(file_path, subtask_num):
                print("✅")
            else:
                print("❌")
                all_valid = False
    
    if not all_valid:
        print("\n⚠️  Some files have format issues. Proceeding anyway...")
    
    # Create temporary directory structure
    temp_dir = Path(submission_dir) / "_temp_submission"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir()
    
    print(f"\n📦 Creating zip file structure...")
    
    # Copy files to proper structure
    for subtask_num, files in sorted(subtasks.items()):
        subtask_folder = temp_dir / f"subtask_{subtask_num}"
        subtask_folder.mkdir()
        
        print(f"  Creating subtask_{subtask_num}/ folder...")
        for file_path in files:
            filename = os.path.basename(file_path)
            dest_path = subtask_folder / filename
            shutil.copy2(file_path, dest_path)
            print(f"    ✓ {filename}")
    
    # Create zip file
    print(f"\n📦 Creating zip file: {output_zip}")
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for subtask_num in sorted(subtasks.keys()):
            subtask_folder = temp_dir / f"subtask_{subtask_num}"
            for file_path in subtask_folder.glob("pred_*.jsonl"):
                arcname = f"subtask_{subtask_num}/{file_path.name}"
                zipf.write(file_path, arcname)
                print(f"    Added: {arcname}")
    
    # Cleanup
    shutil.rmtree(temp_dir)
    
    # Verify zip file
    zip_size = os.path.getsize(output_zip) / (1024 * 1024)  # MB
    print(f"\n✅ Submission zip created successfully!")
    print(f"   File: {output_zip}")
    print(f"   Size: {zip_size:.2f} MB")
    print(f"   Subtasks: {', '.join([f'{k} ({len(v)} files)' for k, v in sorted(subtasks.items())])}")
    
    # List contents
    print(f"\n📋 Zip file contents:")
    with zipfile.ZipFile(output_zip, 'r') as zipf:
        for name in sorted(zipf.namelist()):
            print(f"    {name}")
    
    return True

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Create submission zip file for SemEval-2026-Task-3',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--submission_dir',
        type=str,
        default='submission',
        help='Directory containing subtask_X folders with prediction files (default: submission)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='submission.zip',
        help='Output zip file name (default: submission.zip)'
    )
    
    args = parser.parse_args()
    
    # Convert to absolute path
    submission_dir = os.path.abspath(args.submission_dir)
    output_zip = os.path.abspath(args.output)
    
    success = create_submission_zip(submission_dir, output_zip)
    
    if success:
        print(f"\n{'='*90}")
        print("✅ Submission zip file ready!")
        print(f"   Upload this file to the competition platform: {output_zip}")
        print(f"{'='*90}\n")
        return 0
    else:
        print(f"\n❌ Failed to create submission zip file")
        return 1

if __name__ == '__main__':
    import sys
    sys.exit(main())
