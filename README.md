# Packaging Artwork Quality Control Pipeline

Complete automated solution for detecting and analyzing differences between reference and test artwork images using OpenCV and AI.

## Overview

This pipeline performs the following tasks:

1. **Image Extraction** - Extract reference image from PDF and test image from file
2. **Region Detection** - Automatically detect artwork regions with user selection
3. **Visual Comparison** - Create color-coded overlay showing differences
4. **Detailed Analysis** - Generate individual error patch reports
5. **AI Report** - Use Gemini AI to provide intelligent analysis and recommendations

## Output Files

The pipeline generates:
- `01_reference_region.png` - Extracted reference artwork region
- `02_test_region.png` - Extracted test artwork region  
- `00_overlay_color_diff.png` - Color-coded comparison (Red=Missing, Blue=Added)
- `Error_XX_patch.png` - Individual error region patches
- `01_gemini_analysis_report.txt` - AI-powered analysis report

## Quick Start

### Prerequisites

Install dependencies:
```bash
pip install -r requirements.txt
```

Set Gemini API Key (optional, for AI analysis):
```bash
# Create .env file or set environment variable
export GOOGLE_API_KEY="your-api-key"
```

### Run Full Pipeline

```bash
python pipeline.py
```

The script will:
1. Ask you to select the reference region from PDF
2. Ask you to provide path to test image
3. Ask you to select the test region
4. Generate visual reports and analysis

### Run Individual Components

**Extract Images Only:**
```bash
python crop_image_openvc.py
```

**Compare Pre-extracted Images:**
```python
from compare_label import generate_inspection_report, generate_gemini_report

# Generate visual report
overlay_path, error_regions = generate_inspection_report(
    "reference_image.png", 
    "test_image.png"
)

# Generate AI analysis (requires Gemini API key)
report_path = generate_gemini_report(
    "reference_image.png",
    "test_image.png", 
    overlay_path,
    error_regions
)
```

## File Structure

```
.
├── crop_image_openvc.py       # Image extraction from PDF/file
├── compare_label.py            # Image comparison and analysis
├── pipeline.py                 # Main orchestration script
├── test_validation.py          # Validation and testing
├── requirements.txt            # Python dependencies
├── gg-key.json                # Gemini API credentials
├── README.md                  # This file
├── cropped_regions/           # Output: extracted image regions
├── inspection_reports/        # Output: analysis reports
└── nhung_artwork/             # Sample reference PDFs
```

## Module Details

### crop_image_openvc.py

**Functions:**
- `convert_pdf_to_image(pdf_path, temp_image_path)` - Convert PDF first page to PNG
- `detect_and_crop_artwork(image_path, output_name, output_dir)` - Detect and extract artwork region
- `get_reference_and_test_images(pdf_path, test_image_path)` - Complete extraction workflow

**Usage:**
```python
from crop_image_openvc import get_reference_and_test_images

ref_path, test_path = get_reference_and_test_images(
    pdf_path="path/to/reference.pdf",
    test_image_path="path/to/test.png"
)
```

### compare_label.py

**Functions:**
- `generate_inspection_report(ref_path, test_path, output_dir)` - Create visual comparison
- `generate_gemini_report(ref_path, test_path, overlay_path, error_regions, output_dir)` - Generate AI analysis
- `load_gemini_api_key(key_file)` - Load API credentials
- `image_to_base64(image_path)` - Convert image to base64 for API

**Features:**
- Color-coded diff (Red=Missing elements, Blue=Added elements)
- Individual error region extraction
- Side-by-side reference/test comparison for each error
- AI-powered analysis with recommendations

**Usage:**
```python
from compare_label import generate_inspection_report, generate_gemini_report

# Visual comparison
overlay_path, error_regions = generate_inspection_report(
    "reference.png",
    "test.png"
)

# AI analysis
report_path = generate_gemini_report(
    "reference.png",
    "test.png",
    overlay_path,
    error_regions
)
```

### pipeline.py

**Main Entry Point:**
- Orchestrates complete workflow
- Handles user prompts
- Generates summary report

**Usage:**
```bash
python pipeline.py

# Or with arguments
python pipeline.py "path/to/reference.pdf" "path/to/test.png"
```

## Configuration

### PDF Settings
Edit in `crop_image_openvc.py`:
```python
PDF_PATH = r'nhung_artwork\4\...\file.pdf'
OUTPUT_DIR = 'cropped_regions'
```

### Image Detection Settings
Edit thresholds in `detect_and_crop_artwork()`:
```python
_, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)  # Adjust threshold
kernel = np.ones((15, 15), np.uint8)  # Adjust kernel size
```

### Comparison Settings
Edit in `generate_inspection_report()`:
```python
_, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)  # Diff threshold
if cv2.contourArea(contour) > 50:  # Min error size to report
```

## Troubleshooting

### "Cannot read image" error
- Check image path is correct
- Ensure image format is PNG, JPG, or JPEG
- Verify file is not corrupted

### "Click to Select Region" window not responding
- On Linux/Mac: Make sure X11 forwarding is enabled
- On Windows: Ensure OpenCV window is in focus
- Press ENTER to select largest region instead of clicking

### Gemini API errors
- Verify `GOOGLE_API_KEY` environment variable is set
- Check internet connection
- Ensure API quota not exceeded

### PDF extraction fails
- Verify PDF file path is correct
- Ensure PDF is readable and not encrypted
- Check PyMuPDF library installation: `pip install PyMuPDF`

## Advanced Usage

### Custom Comparison with Callbacks

```python
import cv2
from compare_label import generate_inspection_report

# Get results with details
overlay_path, error_regions = generate_inspection_report(
    "ref.png", "test.png", output_dir="custom_report"
)

# Process each error
for error in error_regions:
    print(f"Error {error['error_num']}: {error['location']}")
    print(f"Patch: {error['patch_file']}")
```

### Batch Processing Multiple Images

```python
from pipeline import run_complete_pipeline
import glob

for test_image in glob.glob("test_images/*.png"):
    results = run_complete_pipeline(
        test_image_path=test_image
    )
    print(f"Processed {test_image}: {len(results['errors'])} errors found")
```

## Output Format

### Analysis Report (txt)
```
============================================================
PACKAGING ARTWORK INSPECTION REPORT
============================================================
Generated: 2024-05-06 10:30:45

Reference Image: 01_reference_region.png
Test Image: 02_test_region.png
Total Errors Found: 3

------------------------------------------------------------
GEMINI AI ANALYSIS
------------------------------------------------------------
[AI-generated analysis and recommendations]

------------------------------------------------------------
ERROR REGIONS DETECTED
------------------------------------------------------------

Error 1: Location (100, 50, 200, 150)
  Patch file: inspection_reports/Error_01_patch.png

Error 2: Location (300, 200, 150, 100)  
  Patch file: inspection_reports/Error_02_patch.png
...
```

### Visual Outputs
- **Overlay Image** (`00_overlay_color_diff.png`)
  - Red areas: Missing from test (in reference)
  - Blue areas: Extra in test (not in reference)
  - All errors annotated with error numbers

- **Error Patches** (`Error_XX_patch.png`)
  - Side-by-side comparison of error region
  - Reference on left, Test on right
  - With context padding around error

## Performance Tips

1. **Reduce Image Resolution**: 
   - For large images, resize to reasonable size before processing

2. **Adjust Thresholds**:
   - If too many false positives, increase threshold values
   - If missing errors, decrease threshold values

3. **Parallel Processing**:
   - Process multiple images in separate processes

## License

This project is part of Olam International Quality Control Systems.

## Support

For issues or questions, please review:
- Error messages and logs
- Sample data in `sample_data/` folder
- Function docstrings in source files
