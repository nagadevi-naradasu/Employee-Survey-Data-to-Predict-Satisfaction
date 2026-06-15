"""
Employee Survey Analysis - Complete Pipeline Runner
Runs all steps: data generation -> preprocessing -> analysis -> text -> modeling
"""
import subprocess
import sys
import time

steps = [
    ("Generating synthetic data", "python src/data_generation.py"),
    ("Preprocessing and merging", "python src/data_preprocessing.py"),
    ("Statistical analysis", "python src/statistical_analysis.py"),
    ("Text analytics and feature engineering", "python src/text_analytics.py"),
    ("Predictive modeling", "python src/modeling.py"),
]

print("=" * 60)
print("EMPLOYEE SURVEY ANALYSIS - FULL PIPELINE")
print("=" * 60)

for step_name, command in steps:
    print(f"\n{'='*60}")
    print(f"  RUNNING: {step_name}")
    print(f"{'='*60}")
    start = time.time()
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    elapsed = time.time() - start

    print(result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout)
    if result.stderr:
        print(f"STDERR: {result.stderr[:500]}")

    if result.returncode == 0:
        print(f"[OK] {step_name} completed in {elapsed:.1f}s")
    else:
        print(f"[FAIL] {step_name} FAILED (exit code {result.returncode})")
        sys.exit(1)

print(f"\n{'='*60}")
print("[OK] FULL PIPELINE COMPLETE")
print("=" * 60)
print("\nNext steps:")
print("  - Launch dashboard:  streamlit run dashboard/app.py")
print("  - View notebooks:    jupyter notebook notebooks/")
print("  - Read report:       reports/final_report.md")
