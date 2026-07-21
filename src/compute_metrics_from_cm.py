import json
import numpy as np
import csv
import argparse
import os

def generate_metrics_csv(cm_path, output_csv):
    """
    Reads a confusion matrix from a text file, calculates Precision, Recall, 
    and F1-Score for each class, and saves the results to a CSV.
    Also calculates the average of these metrics excluding the Ground class.
    """
    # 1. Load the confusion matrix
    try:
        with open(cm_path, 'r') as f:
            cm_list = json.load(f)
        cm = np.array(cm_list)
    except json.JSONDecodeError:
        print("Error: The file is not formatted as valid JSON.")
        return
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    num_classes = cm.shape[0]
    print(f"Loaded Confusion Matrix ({num_classes}x{num_classes}):\n{cm}\n")

    # Define class names (matching your N_CLASSES=5 structure)
    class_names = ["Ground", "Tower", "Power lines", "Wind turbine", "Surrounding"]
    
    # Fallback if the matrix dimensions don't match the expected 5 classes
    if num_classes != len(class_names):
        class_names = [f"Class {i}" for i in range(num_classes)]

    # 2. Calculate metrics
    metrics_data = []
    non_ground_precisions = []
    non_ground_recalls = []
    non_ground_f1s = []
    
    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        metrics_data.append([class_names[i], precision, recall, f1])
        print(f"{class_names[i]:<15} -> Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
        
        # Accumulate metrics for all classes except Ground (index 0)
        if i > 0:
            non_ground_precisions.append(precision)
            non_ground_recalls.append(recall)
            non_ground_f1s.append(f1)

    # 3. Calculate and append the average row
    if non_ground_precisions:
        avg_precision = sum(non_ground_precisions) / len(non_ground_precisions)
        avg_recall = sum(non_ground_recalls) / len(non_ground_recalls)
        avg_f1 = sum(non_ground_f1s) / len(non_ground_f1s)
        
        # Append an empty row for visual separation, then the averages
        metrics_data.append([]) 
        metrics_data.append(['Average (w/o Ground)', avg_precision, avg_recall, avg_f1])
        
        print("-" * 65)
        print(f"{'Average (w/o Ground)':<15} -> Precision: {avg_precision:.4f} | Recall: {avg_recall:.4f} | F1: {avg_f1:.4f}")

    # 4. Save to CSV
    with open(output_csv, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['Class', 'Precision', 'Recall', 'F1-Score'])
        writer.writerows(metrics_data)
        
    print(f"\nMetrics successfully saved to: {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute classification metrics from a saved confusion matrix.")
    parser.add_argument('--cm_file', type=str, 
                        # default='src/results/towers/test_metrics/confusion_matrix_0715-1353_tow_e186_iou77_TOWERS4096_V3.txt',
                        # default='src/results/towers/test_metrics/confusion_matrix_0630-1401_tow_e136_TOWERS.txt',
                        default='src/results/towers/test_metrics/confusion_matrix_0716-0955_tow_e297_iou76_4096_V3.txt',
                        help="Path to the confusion matrix .txt file.")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.cm_file):
        print(f"File not found: {args.cm_file}")
    else:
        # Get the directory and the base filename
        dir_name = os.path.dirname(args.cm_file)
        base_name = os.path.basename(args.cm_file)
        name_without_ext = os.path.splitext(base_name)[0]
        
        # Strip the "confusion_matrix_" prefix to get just the model name
        prefix = "confusion_matrix_"
        if name_without_ext.startswith(prefix):
            model_name = name_without_ext[len(prefix):]
        else:
            model_name = name_without_ext
            
        # Generate the output csv path (e.g., modelname_metrics.csv)
        out_csv = os.path.join(dir_name, f"fscore_{model_name}_metrics.csv")
        
        generate_metrics_csv(args.cm_file, out_csv)