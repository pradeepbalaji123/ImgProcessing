import matplotlib.pyplot as plt
import cv2
def show_comparison(original, processed, title="Result"):
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1)
    plt.title("Original")
    if len(original.shape) == 2:
        plt.imshow(original, cmap='gray')
    else:
        plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.subplot(1,2,2)
    plt.title(title)
    if len(processed.shape) == 2:
        plt.imshow(processed, cmap='gray')
    else:
        plt.imshow(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.tight_layout()
    plt.show()