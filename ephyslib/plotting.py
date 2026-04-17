from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import numpy as np


def scatter_with_images(ax, X, images, zoom=0.5):
    """Create a scatter plot with images instead of points."""
    for i, (x, y) in enumerate(X):
        img = images[i]
        imagebox = OffsetImage(img, zoom=zoom)
        ab = AnnotationBbox(imagebox, (x, y), frameon=False)
        ax.add_artist(ab)


def load_and_crop_image(image_path, size=(32, 32), circular_cutout=True):
    """Load image, resize, and apply a circular mask."""
    img = Image.open(image_path).convert("RGBA")
    img = img.resize(size, Image.LANCZOS)

    if circular_cutout:
        # Create a circular mask
        mask = Image.new("L", size, 0)
        # draw = Image.new("L", size, 255)
        draw_mask = Image.new("L", size, 0)

        # Create a circle mask
        cx, cy = size[0] // 2, size[1] // 2
        r = min(cx, cy)
        for x in range(size[0]):
            for y in range(size[1]):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r**2:
                    draw_mask.putpixel((x, y), 255)

        mask.paste(draw_mask, (0, 0))
        img.putalpha(mask)  # Apply circular transparency
    return img


def plot_rdm_with_imlabels(
    ax, rdm, images, imlabelmask=None, n_labelrows=1, n_offsets=1, imlabel_zoom=0.1
):
    rdm_with_empty = np.empty((n_labelrows, len(rdm)))
    rdm_with_empty.fill(np.nan)
    rdm_with_empty = np.concatenate((rdm_with_empty, rdm), axis=0)
    im = ax.imshow(rdm_with_empty)
    plt.colorbar(ax=ax, mappable=im, shrink=0.5)
    ax.axis("off")
    x = np.arange(len(rdm))
    y = (np.arange(len(rdm)) % n_offsets) * (n_labelrows / n_offsets)
    X = np.array((x, y)).T
    if not imlabelmask is None:
        X = X[imlabelmask]
        images = images[imlabelmask]
    scatter_with_images(ax, X, images, zoom=imlabel_zoom)
