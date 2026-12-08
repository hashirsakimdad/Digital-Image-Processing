# Digital Image Processing

Lab code for the Digital Image Processing course (Fall 2026, PAF-IAST), by Hashir (Reg No B23F0435AI108).

| Lab | Topic | Code |
|-----|-------|------|
| Lab 1 | Image loading, properties, pixel access, saving (OpenCV, Pillow, Matplotlib) | `Lab Tasks/Lab task 1/labtask1.ipynb` |
| Lab 2 | Colour conversion, crop, resize, flip | `generate_lab_outputs.py` (section for Lab 2) |
| Lab 3 | Arithmetic operations, white-space count, bounding boxes | `Lab Tasks/Lab task 3/labtask3.ipynb` |
| Lab 4 | Two-image operations, blending, bitwise masks, change detection | `Lab Tasks/Lab task 4/labtask4.ipynb` |
| Lab 5 | Intensity transformations for retinal image enhancement | `Lab Tasks/Lab task 5/labtask5.ipynb` |
| Lab 6 | Bit plane slicing, histograms, contrast stretching, histogram equalization | `Lab Tasks/Lab task 6/labtask6.ipynb` |
| Lab 7 | Noise identification and restoration with mean, median and Gaussian filters | `Lab Tasks/Lab task 7/labtask7.ipynb` |
| Lab 8 | Edge detection (Sobel, Laplacian, Canny) on recyclable waste images | `Lab Tasks/Lab task 8/labtask8.ipynb` |
| Lab 9 | Fourier transform: 1D/2D DFT, magnitude and phase spectra, fftshift, reconstruction | `Lab Tasks/Lab task 9/labtask9.ipynb` |

`generate_lab_outputs.py` regenerates the Lab 1 to 4 output images from a local input image.

## Data

No images or datasets are included in this repository. The notebooks and script read their input images from local folders, so add those files yourself before running them.

## Requirements

Python 3 with `opencv-python`, `numpy`, `matplotlib` and `pillow`. Lab 7 also uses `scikit-image` for the PSNR check, and Lab 9 uses its built-in sample images (`data.chelsea`, `data.coffee`, `data.rocket`).
