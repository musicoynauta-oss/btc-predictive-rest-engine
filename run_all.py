import sys
import subprocess

def run_pipeline_module(script_path: str):
    """
    Executes a pipeline module natively using the active Python environment.
    Halts execution immediately if any module throws an unhandled exception.
    """
    print(f"\n" + "="*70)
    print(f"[PIPELINE STEP] Executing: {script_path}")
    print("="*70)
    
    # Run script using the same interpreter execution context
    result = subprocess.run([sys.executable, script_path], capture_output=False)
    
    if result.returncode != 0:
        print(f"\n[CRITICAL FAILURE] Pipeline halted. Breakdown in: {script_path}")
        sys.exit(1)
        
    print(f"[SUCCESS] Step {script_path} verified.")

if __name__ == "__main__":
    print("======================================================================")
    print("===            STARTING CORES FINTECH & CRYPTO PIPELINE            ===")
    print("======================================================================\n")
    
    # Chronological execution path flow validation
    run_pipeline_module("src/ingestion.py")
    run_pipeline_module("src/features.py")
    run_pipeline_module("src/statistics.py")
    run_pipeline_module("src/train.py")
    
    print("\n======================================================================")
    print("===        PRODUCTION ENVIRONMENT STABLE - ARTEFACTS SERIATED      ===")
    print("======================================================================")
