from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
import numpy as np

def per_class_specificity(cm):
    """
    Computes per-class specificity given a confusion matrix.
    """
    num_classes = cm.shape[0]
    specificities = []
    for i in range(num_classes):
        tn = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
        fp = np.sum(cm[:, i]) - cm[i, i]
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificities.append(specificity)
    return specificities

def evaluate(y_true, y_pred, y_prob):
    """
    Minimal evaluation set (Accuracy, Precision, Recall, F1, AUC, Specificity).
    Matches base paper for comparability.
    """
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    
    # y_prob should be shape (N, num_classes)
    if y_prob.shape[1] > 1:
        auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    else:
        auc = 0.0 # Fallback
        
    cm = confusion_matrix(y_true, y_pred)
    specificities = per_class_specificity(cm)
    avg_specificity = np.mean(specificities)
    
    return dict(
        accuracy=acc,
        precision=p,
        recall=r,
        f1=f1,
        auc=auc,
        specificity=avg_specificity,
        confusion_matrix=cm.tolist()
    )
