from OWDSG import OWDSG
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml

# Load a real image dataset (28x28 images, 10 classes)
X_real, y_real = fetch_openml('Fashion-MNIST', version=1, return_X_y=True, as_frame=False)
X_real = X_real.astype(np.float32) / 255.
y_real = y_real.astype(int)

# Generate data stream from the real dataset
n_chunks = 100
n_c = 6
n_n = 4
n_drifts = 2
stream = OWDSG(n_drifts = n_drifts,
            n_novel = n_n,
            n_classes = n_c,
            n_chunks = n_chunks,
            chunk_size = 200,
            percentage_novel = 0.1,
            random_state = 443,
            hide_label = False,
            X = X_real,
            y = y_real,
            smooth_drift = True,
            force_overlap = True)

print('Concept drift in chunks:', stream.get_drift_gt())

# Visualize mean images of all known classes
class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal']
chunks_vis = [1, 25, 37, 50, 75, 81, 99]
n_vis = len(chunks_vis)

fig, ax = plt.subplots(n_c,n_vis,figsize=(1.5*n_vis,1.6*n_c))

for i_id, i_chunk in enumerate(chunks_vis):
    X, y = stream.get_chunk(i_chunk)

    for c in range(n_c):
        # Mean image of the class in the chunk
        image = X[y==c].mean(axis=0)
        ax[c, i_id].imshow(image.reshape(28,28), cmap='gray', vmin=0, vmax=1)
        ax[c, i_id].set_xticks([])
        ax[c, i_id].set_yticks([])

    n_past = np.sum(np.asarray(stream.get_drift_gt()) < i_chunk)
    ax[0, i_id].set_title('chunk %i\n(drifts: %i)' % (i_chunk, n_past))

for c in range(n_c):
    ax[c,0].set_ylabel(class_names[c])

plt.tight_layout()
plt.savefig('examples/figures/images_real_overlap.png')
