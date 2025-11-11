import pandas as pd
import sys
import os

def remove_odd_columns(csv_path, output_path=None):
    """
    Remove all odd-numbered columns except the first from a CSV file.
    
    Parameters:
        csv_path (str): Path to the input CSV file.
        output_path (str, optional): Path to save the modified CSV. 
                                     If None, overwrites the input file.
    """
    # Read the CSV
    df = pd.read_csv(csv_path)
    
    # Keep the first column and all even-indexed columns (starting at zero)
    df = df.iloc[:, [0] + [i for i in range(1, df.shape[1]) if i % 2 == 1]]
    
    # Determine output path
    if output_path is None:
        output_path = csv_path
    
    # Save modified CSV
    df.to_csv(output_path, index=False)
    print(f"Processed CSV saved to: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python remove_odd_columns.py <input_csv_path> [<output_csv_path>]")
        sys.exit(1)

    input_csv = sys.argv[1]
    output_csv = sys.argv[2] if len(sys.argv) > 2 else None

    if not os.path.exists(input_csv):
        print(f"Error: File '{input_csv}' does not exist.")
        sys.exit(1)

    remove_odd_columns(input_csv, output_csv)
