import numpy as np
import skimage.io as skio
from skimage.transform import resize
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from harris import get_harris_corners, dist_SSD


# helper function to visualize matches

def visualize_matches(img1, img2, coords1, coords2, matches, title="Feature Matches"):
    """
    Visualize matching points between two images.
    Matches are numbered from best (1) to worst, with larger dots.
    Each match is color-coded with the same color on both images.

    LLM assisted with the code for this function.
    """
    # Sort matches by ratio (lower is better) to number them from best to worst
    sorted_matches = sorted(matches, key=lambda x: x[3])
    
    # Generate a color palette for matches
    # Use HSV color space to get evenly distributed colors
    num_matches = len(sorted_matches)
    colors = []
    for i in range(num_matches):
        hue = i / max(num_matches, 1)  # Distribute hues evenly
        # Convert HSV to RGB (using matplotlib's hsv_to_rgb)
        rgb = mcolors.hsv_to_rgb([hue, 0.8, 0.9])  # High saturation and value for visibility
        colors.append((int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)))
    
    # Convert images to RGB if needed
    if len(img1.shape) == 2:
        img1_rgb = np.stack([img1, img1, img1], axis=2)
    elif img1.shape[2] == 4:
        img1_rgb = img1[:, :, :3]
    else:
        img1_rgb = img1.copy()
    
    if len(img2.shape) == 2:
        img2_rgb = np.stack([img2, img2, img2], axis=2)
    elif img2.shape[2] == 4:
        img2_rgb = img2[:, :, :3]
    else:
        img2_rgb = img2.copy()
    
    # Create side-by-side visualization
    h1, w1 = img1_rgb.shape[:2]
    h2, w2 = img2_rgb.shape[:2]
    max_h = max(h1, h2)
    
    # Pad images to same height
    if h1 < max_h:
        pad = np.zeros((max_h - h1, w1, 3), dtype=img1_rgb.dtype)
        img1_rgb = np.vstack([img1_rgb, pad])
    if h2 < max_h:
        pad = np.zeros((max_h - h2, w2, 3), dtype=img2_rgb.dtype)
        img2_rgb = np.vstack([img2_rgb, pad])
    
    combined = np.hstack([img1_rgb, img2_rgb])
    
    # Draw matches with color coding and numbering
    for match_idx, match in enumerate(sorted_matches):
        idx1, idx2, _, ratio = match
        y1, x1 = coords1[0, idx1], coords1[1, idx1]
        y2, x2 = coords2[0, idx2], coords2[1, idx2]
        match_number = match_idx + 1
        
        # Get color for this match
        color = colors[match_idx]
        
        # Draw larger circles at match points (radius increased from 5 to 10)
        radius = 10
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dy*dy + dx*dx <= radius*radius:
                    y1_idx, x1_idx = int(y1) + dy, int(x1) + dx
                    y2_idx, x2_idx = int(y2) + dy, int(x2) + dx
                    if 0 <= y1_idx < img1_rgb.shape[0] and 0 <= x1_idx < img1_rgb.shape[1]:
                        combined[y1_idx, x1_idx] = color
                    if 0 <= y2_idx < img2_rgb.shape[0] and 0 <= x2_idx < img2_rgb.shape[1]:
                        combined[y2_idx, x2_idx + w1] = color
    
    # Create figure and plot
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.imshow(combined.astype(np.uint8))
    ax.set_title(f"{title} ({len(matches)} matches)")
    ax.axis('off')
    
    # Add numbered labels on the matches
    for match_idx, match in enumerate(sorted_matches):
        idx1, idx2, _, ratio = match
        y1, x1 = coords1[0, idx1], coords1[1, idx1]
        y2, x2 = coords2[0, idx2], coords2[1, idx2]
        match_number = match_idx + 1
        
        # Get color for this match (normalized to 0-1 for matplotlib)
        color_normalized = tuple(c/255.0 for c in colors[match_idx])
        
        # Add text labels with colored background matching the match color
        ax.text(x1, y1 - 15, str(match_number), fontsize=12, fontweight='bold',
                color='white', bbox=dict(boxstyle='round', facecolor=color_normalized, alpha=0.8),
                ha='center', va='center')
        ax.text(x2 + w1, y2 - 15, str(match_number), fontsize=12, fontweight='bold',
                color='white', bbox=dict(boxstyle='round', facecolor=color_normalized, alpha=0.8),
                ha='center', va='center')
    
    return fig

def visualize_descriptors(img1, img2, coords1, coords2, match_idx, desc2_idx, desc2_second_idx, title="Descriptor Comparison"):
    """
    Visualize descriptors in a 3-column display using original image colors:
    - Column 1: Descriptor from Image 1
    - Column 2: 1st NN in Image 2 (closest match)
    - Column 3: 2nd NN in Image 2 (second closest)

    LLM assisted with the code for this function.
    """
    # Get coordinates for the matches
    y1, x1 = int(coords1[0, match_idx]), int(coords1[1, match_idx])
    y2_closest, x2_closest = int(coords2[0, desc2_idx]), int(coords2[1, desc2_idx])
    y2_second, x2_second = int(coords2[0, desc2_second_idx]), int(coords2[1, desc2_second_idx])
    
    # Extract 40x40 patches from original color images
    def extract_patch(img, y, x, size=20):
        y_min = max(0, y - size)
        y_max = min(img.shape[0], y + size)
        x_min = max(0, x - size)
        x_max = min(img.shape[1], x + size)
        patch = img[y_min:y_max, x_min:x_max]
        return patch
    
    patch1 = extract_patch(img1, y1, x1)
    patch2_closest = extract_patch(img2, y2_closest, x2_closest)
    patch2_second = extract_patch(img2, y2_second, x2_second)
    
    # Resize patches to 8x8 (same as descriptor extraction)
    patch1_resized = resize(patch1, (8, 8), anti_aliasing=True)
    patch2_closest_resized = resize(patch2_closest, (8, 8), anti_aliasing=True)
    patch2_second_resized = resize(patch2_second, (8, 8), anti_aliasing=True)
    
    # Normalize to [0, 1] if needed
    if patch1_resized.max() > 1.0:
        patch1_resized = patch1_resized / 255.0
    if patch2_closest_resized.max() > 1.0:
        patch2_closest_resized = patch2_closest_resized / 255.0
    if patch2_second_resized.max() > 1.0:
        patch2_second_resized = patch2_second_resized / 255.0
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    # Display patches with original colors
    if len(patch1_resized.shape) == 2:
        # Grayscale image
        im0 = axes[0].imshow(patch1_resized, cmap='gray', interpolation='nearest', vmin=0, vmax=1)
    else:
        # Color image
        im0 = axes[0].imshow(patch1_resized, interpolation='nearest')
    axes[0].set_title('Descriptor from Image 1')
    axes[0].axis('off')
    
    if len(patch2_closest_resized.shape) == 2:
        im1 = axes[1].imshow(patch2_closest_resized, cmap='gray', interpolation='nearest', vmin=0, vmax=1)
    else:
        im1 = axes[1].imshow(patch2_closest_resized, interpolation='nearest')
    axes[1].set_title('1st NN in Image 2')
    axes[1].axis('off')
    
    if len(patch2_second_resized.shape) == 2:
        im2 = axes[2].imshow(patch2_second_resized, cmap='gray', interpolation='nearest', vmin=0, vmax=1)
    else:
        im2 = axes[2].imshow(patch2_second_resized, interpolation='nearest')
    axes[2].set_title('2nd NN in Image 2')
    axes[2].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    return fig


def draw_corners_on_image(img, coords, color=[255, 0, 0], radius=5):
    """
    Draw corners on an image as circles.

    LLM assisted with the code for this function.
    """
    img_with_corners = img.copy()
    
    # Ensure image is in color format (RGB)
    if len(img_with_corners.shape) == 2:
        img_with_corners = np.stack([img_with_corners, img_with_corners, img_with_corners], axis=2)
    elif img_with_corners.shape[2] == 4:
        img_with_corners = img_with_corners[:, :, :3]
    
    # Draw corners
    for i in range(coords.shape[1]):
        y, x = coords[0, i], coords[1, i]
        y_int, x_int = int(y), int(x)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dy*dy + dx*dx <= radius*radius:
                    y_idx = y_int + dy
                    x_idx = x_int + dx
                    if 0 <= y_idx < img_with_corners.shape[0] and 0 <= x_idx < img_with_corners.shape[1]:
                        img_with_corners[y_idx, x_idx] = color
    
    return img_with_corners


def non_maximum_suppression(h, coords, window_size=160):
    if coords.shape[1] == 0:
        return coords
    
    corners = []
    for i in range(coords.shape[1]):
        y, x = int(coords[0, i]), int(coords[1, i])
        if 0 <= y < h.shape[0] and 0 <= x < h.shape[1]:
            corners.append((y, x, h[y, x]))
    
    if len(corners) == 0:
        return coords
    
    kept_corners = []
    h_height, h_width = h.shape
    
    # store max corner for each window
    window_max_corners = {}
    
    for y, x, harris_val in corners:
        window_y = y // window_size
        window_x = x // window_size
        window_key = (window_y, window_x)
        
        if window_key not in window_max_corners:
            window_max_corners[window_key] = (y, x, harris_val)
        else:
            existing_y, existing_x, existing_val = window_max_corners[window_key]
            if harris_val > existing_val:
                window_max_corners[window_key] = (y, x, harris_val)
    
    for window_key, (y, x, harris_val) in window_max_corners.items():
        kept_corners.append((y, x))
    
    if len(kept_corners) == 0:
        return np.array([[], []], dtype=coords.dtype)
    
    coords_filtered = np.array(kept_corners).T  
    return coords_filtered

def feature_description_extract(img, coords):
    feature_descriptors = []
    
    for i in range(coords.shape[1]):
        y, x = int(coords[0, i]), int(coords[1, i])
        
        y_min = max(0, y - 20)
        y_max = min(img.shape[0], y + 20)
        x_min = max(0, x - 20)
        x_max = min(img.shape[1], x + 20)
        
        window = img[y_min:y_max, x_min:x_max]
        
        if window.size > 0:
            downscaled_window = resize(window, (8, 8), anti_aliasing=True) 

            desc = downscaled_window.flatten()
            
            # Bias/Gain normalize
            desc = desc - np.mean(desc)
            std = np.std(desc)
            if std > 1e-5:
                desc = desc / std
            
            feature_descriptors.append(desc)
        else:
            feature_descriptors.append(np.zeros(64))

    return np.array(feature_descriptors)

def feature_matching(desc1, desc2, threshold=0.5):
    matches = []
    ratios = []

    for i in range(desc1.shape[0]):
        distances = []
        for j in range(desc2.shape[0]):
            desc1_reshaped = desc1[i].reshape(1, -1)
            desc2_reshaped = desc2[j].reshape(1, -1)
            dist = dist_SSD(desc1_reshaped, desc2_reshaped)
            distances.append(dist[0, 0])

        distances = np.array(distances)
        sorted_idx = np.argsort(distances)

        best_idx = sorted_idx[0]
        second_best_idx = sorted_idx[1]

        d1 = distances[best_idx]
        d2 = distances[second_best_idx]

        ratio = d1 / d2
        ratios.append(ratio)

        if ratio < threshold:
            matches.append((i, best_idx, second_best_idx, ratio))

    return matches, np.array(ratios)

def plot_ratio_histogram(ratios, threshold, title="NNDR Distribution"):
    """
    Plot histogram of distance ratios with threshold line displayed.

    LLM assisted with the code for this function.
    """
    plt.figure(figsize=(10, 6))
    plt.hist(ratios, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(x=threshold, color='r', linestyle='--', linewidth=2, 
                label=f'Threshold = {threshold}')
    plt.xlabel('Distance Ratio (d1/d2)')
    plt.ylabel('Frequency')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    return plt.gcf()


def process_image_pair_with_feature_matching(img1_path, img2_path, prefix1, prefix2, threshold=0.5):
    """
    Process a pair of images with feature matching:
    1. Get Harris corners with NMS
    2. Extract feature descriptors
    3. Match features
    4. Display histogram with threshold
    5. Visualize matching points
    6. Display top 5 matches
    7. Display descriptor comparisons for top matches
    """
    # Load images
    img1 = skio.imread(img1_path)
    img2 = skio.imread(img2_path)
    
    # Convert to grayscale
    if len(img1.shape) == 3:
        img1_gray = np.mean(img1, axis=2)
    else:
        img1_gray = img1
    
    if len(img2.shape) == 3:
        img2_gray = np.mean(img2, axis=2)
    else:
        img2_gray = img2
    
    # Normalize to [0, 1] range for Harris corner detection
    img1_gray_norm = img1_gray.astype(float) / 255.0
    img2_gray_norm = img2_gray.astype(float) / 255.0
    
    # Get Harris corners with non-maximum suppression
    print(f"\n=== Processing {prefix1} and {prefix2} ===")
    h1, coords1 = get_harris_corners(img1_gray_norm)
    h2, coords2 = get_harris_corners(img2_gray_norm)
    
    print(f"Found {coords1.shape[1]} corners in {prefix1} (regular)")
    print(f"Found {coords2.shape[1]} corners in {prefix2} (regular)")
    
    # Draw and save regular Harris corners
    img1_with_corners = draw_corners_on_image(img1, coords1, color=[255, 0, 0], radius=5)
    img2_with_corners = draw_corners_on_image(img2, coords2, color=[255, 0, 0], radius=5)
    skio.imsave(f'../web/assets/{prefix1}_harris.jpg', img1_with_corners)
    skio.imsave(f'../web/assets/{prefix2}_harris.jpg', img2_with_corners)
    print(f"Saved {prefix1} and {prefix2} with regular Harris corners")
    
    # Apply non-maximum suppression with 160x160 window
    coords1_nms = non_maximum_suppression(h1, coords1, window_size=160)
    coords2_nms = non_maximum_suppression(h2, coords2, window_size=160)
    
    print(f"Found {coords1_nms.shape[1]} corners in {prefix1} (with NMS)")
    print(f"Found {coords2_nms.shape[1]} corners in {prefix2} (with NMS)")
    
    # Draw and save NMS Harris corners
    img1_with_corners_nms = draw_corners_on_image(img1, coords1_nms, color=[0, 255, 0], radius=5)
    img2_with_corners_nms = draw_corners_on_image(img2, coords2_nms, color=[0, 255, 0], radius=5)
    skio.imsave(f'../web/assets/{prefix1}_harris_nms.jpg', img1_with_corners_nms)
    skio.imsave(f'../web/assets/{prefix2}_harris_nms.jpg', img2_with_corners_nms)
    print(f"Saved {prefix1} and {prefix2} with NMS Harris corners")
    
    # Extract feature descriptors
    print("Extracting feature descriptors...")
    desc1 = feature_description_extract(img1_gray, coords1_nms)
    desc2 = feature_description_extract(img2_gray, coords2_nms)
    
    print(f"Extracted {desc1.shape[0]} descriptors from {prefix1}")
    print(f"Extracted {desc2.shape[0]} descriptors from {prefix2}")
    
    # Match features
    print(f"Matching features with threshold={threshold}...")
    matches, ratios = feature_matching(desc1, desc2, threshold=threshold)
    print(f"Found {len(matches)} matches")
    
    # 1. Display histogram with threshold
    print("Creating ratio histogram...")
    fig_hist = plot_ratio_histogram(ratios, threshold, 
                                    title=f"NNDR Distribution - {prefix1} vs {prefix2}")
    plt.savefig(f'../web/assets/{prefix1}_{prefix2}_histogram.png', dpi=150, bbox_inches='tight')
    plt.close(fig_hist)
    print(f"Saved histogram to ../web/assets/{prefix1}_{prefix2}_histogram.png")
    
    # 2. Visualize all matching points
    if len(matches) > 0:
        print("Visualizing matching points...")
        fig_matches = visualize_matches(img1, img2, coords1_nms, coords2_nms, matches,
                                       title=f"Feature Matches - {prefix1} vs {prefix2}")
        plt.savefig(f'../web/assets/{prefix1}_{prefix2}_matches.png', dpi=150, bbox_inches='tight')
        plt.close(fig_matches)
        print(f"Saved matches visualization to ../web/assets/{prefix1}_{prefix2}_matches.png")
        
        # 3. Display descriptor comparisons for top 5 matches
        print("Creating descriptor visualizations for top 5 matches...")
        sorted_matches = sorted(matches, key=lambda x: x[3])[:5]
        
        for i, match in enumerate(sorted_matches):
            idx1, idx2, idx2_second, ratio = match
            fig_desc = visualize_descriptors(img1, img2, coords1_nms, coords2_nms, idx1, idx2, idx2_second,
                                           title=f"Top Match {i+1} - {prefix1} vs {prefix2} (ratio={ratio:.4f})")
            plt.savefig(f'../web/assets/{prefix1}_{prefix2}_descriptor_match_{i+1}.png', 
                       dpi=150, bbox_inches='tight')
            plt.close(fig_desc)
        print(f"Saved descriptor visualizations to ../web/assets/{prefix1}_{prefix2}_descriptor_match_*.png")
    else:
        print(f"No matches found for {prefix1} vs {prefix2} with threshold={threshold}")
    
    return matches, ratios


def process_images_with_feature_matching(threshold=0.4):

    # Process img1 and img2 with feature matching
    matches_12, ratios_12 = process_image_pair_with_feature_matching(
        '../web/assets/img1.JPG', '../web/assets/img2.JPG', 'img1', 'img2', threshold=threshold)
    
    # Process img3 and img4 with feature matching
    matches_34, ratios_34 = process_image_pair_with_feature_matching(
        '../web/assets/img3.JPG', '../web/assets/img4.JPG', 'img3', 'img4', threshold=threshold)
    
    return matches_12, ratios_12, matches_34, ratios_34


if __name__ == '__main__':
    process_images_with_feature_matching(threshold=0.4)
