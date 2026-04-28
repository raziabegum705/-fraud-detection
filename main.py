"""
main.py  –  Full pipeline: generate → train → launch dashboard
Run: python main.py
"""
import os, subprocess, sys

def run(cmd, label):
    print(f"\n{'='*55}\n  {label}\n{'='*55}")
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        print(f"❌ Failed: {label}"); sys.exit(1)
    print(f"✅ Done: {label}")

if __name__ == "__main__":
    if not os.path.exists("data/transactions.csv"):
        run("python data/generate_data.py", "Generating dataset")
    else:
        print("✅ Dataset exists – skipping")

    if not os.path.exists("models/fraud_model.pkl"):
        run("python src/train_model.py", "Training model")
    else:
        print("✅ Model exists – skipping")

    print("\n🚀 Opening dashboard …")
    print("   Open  index.html  in your browser (double-click it)\n")
    # Launch the HTML dashboard in default browser
    import webbrowser, pathlib
    webbrowser.open(pathlib.Path("index.html").resolve().as_uri())
