import sys
import os 

sys.path.append(os.path.join(os.path.dirname(__file__),'src'))

from src import model

def main():
    print("===========================================")
    print("   HYBRID OPTION PRICING ENGINE v1.0       ")
    print("===========================================")

    train_model, X_test, y_test, full_df = model.train_model()

    if train_model:
        print("\nSUCCESS: Pipeline finshed successfully")
    else:
        print("\nFAILURE: Pipeline could not complete")

if __name__ == "__main__":
    main()