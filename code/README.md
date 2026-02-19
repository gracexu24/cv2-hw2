# CV2 HW2: Automatic Feature Matching Across Images

## Install Dependencies
- Python 3
- numpy>=1.20.0
- scikit-image>=0.18.0
- matplotlib>=3.3.0

## To run my code
1. Place all input images in the `web/assets` directory
2. Required input images:
   - `img1.JPG`
   - `img2.JPG`
   - `img3.JPG`
   - `img4.JPG`
3. In the `code` directory, run:
```bash
python main.py
```

## The script will generate:
- Images in the `web/assets` directory (used for `index.html`):
  - `*_original.jpg` - Original images (img1, img2, img3, img4)
  - `*_harris.jpg` - Images with Harris corner detection (red squares)
  - `*_harris_nms.jpg` - Images with Harris corners after non-maximum suppression (green squares, 160x160 window)
  - `*_*_histogram.png` - Distance ratio histograms for image pairs (img1_img2, img3_img4)
  - `*_*_matches.png` - Feature matching visualizations with color-coded and numbered matches
  - `*_*_descriptor_match_*.png` - Descriptor comparisons for top 5 matches (3-column display showing Image 1 descriptor, 1st NN in Image 2, and 2nd NN in Image 2)

## View Results
Open `../web/index.html` in a web browser to view all generated visualizations.

## LLM Usage
Cursor Code used to help generate the code for visualization points and historgram.
