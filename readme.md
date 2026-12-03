
# 🌍 Raniganj Mine Monitor

### Underground Coal Mining Subsidence Bowl Tracking and Surface Crack Prediction in Raniganj Coalfields

A satellite-based ground deformation monitoring and visualization system developed using Sentinel-1 SAR data, InSAR, SBAS time-series analysis and geospatial processing.

The project identifies potential subsidence bowls and estimates relative surface crack susceptibility in the Raniganj coalfield study area.

## Project Overview

Underground coal mining can cause ground deformation, subsidence and surface cracking, potentially affecting infrastructure and surrounding communities.

This project demonstrates the application of satellite radar interferometry to identify ground deformation patterns and potential subsidence regions without requiring continuous ground-based measurements.

## Features

- Interactive satellite and street maps
- LOS deformation velocity visualization
- Cumulative displacement mapping
- Temporal coherence analysis
- Automatic candidate subsidence bowl detection
- Gradient-based surface crack susceptibility mapping
- Individual bowl displacement time-series analysis
- Downloadable CSV results and scientific maps
- Interactive Streamlit dashboard

## Study Area and Dataset

| Parameter | Description |
|---|---|
| Study Area | Raniganj Coalfields, West Bengal, India |
| Satellite | Sentinel-1 |
| Data Type | Single Look Complex (SLC) |
| Orbit Direction | Ascending |
| Relative Orbit | Path 85 |
| Frame | 73 |
| Study Period | 4 January – 27 May 2024 |
| Satellite Acquisitions | 12 |
| Interferograms | 21 |
| Pixel Spacing | 40 metres |
| Raster Dimensions | 333 × 409 |

## Methodology

1. Sentinel-1 SAR data collection using ASF.
2. Interferogram generation using ASF HyP3.
3. Raster cropping and common-grid alignment.
4. Interferogram quality assessment.
5. SBAS network generation.
6. MintPy time-series inversion.
7. LOS velocity and displacement estimation.
8. Connected-component subsidence bowl detection.
9. Gradient-based crack susceptibility assessment.
10. Interactive dashboard development.

## System Architecture

```mermaid
flowchart TD
    A[Sentinel-1 SAR Data] --> B[ASF HyP3]
    B --> C[Interferogram Generation]
    C --> D[Preprocessing and Quality Assessment]
    D --> E[MintPy SBAS Analysis]
    E --> F[LOS Velocity and Displacement]
    F --> G[Candidate Subsidence Bowl Detection]
    G --> H[Crack Susceptibility Mapping]
    F --> I[Frontend Data Export]
    G --> I
    H --> I
    I --> J[Streamlit Dashboard]
```

## Results

| Parameter | Result |
|---|---:|
| Processed Interferograms | 21 |
| Reliable Pixels | 116,914 |
| Reliable Coverage | 86.26% |
| Mean Temporal Coherence | 0.843 |
| Minimum LOS Velocity | -95.26 mm/year |
| Maximum LOS Velocity | 127.71 mm/year |
| Minimum Cumulative LOS Displacement | -47.45 mm |
| Maximum Cumulative LOS Displacement | 37.72 mm |
| Median Velocity Uncertainty | 21.46 mm/year |
| Potential Subsidence Bowls | 35 |
| Total Candidate Bowl Area | 316.32 hectares |
| Largest Candidate Bowl | 48.64 hectares |

### Surface Crack Susceptibility

| Classification | Pixels | Area |
|---|---:|---:|
| Low | 2,724 | 435.84 ha |
| Moderate | 3,166 | 506.56 ha |
| High | 1,107 | 177.12 ha |
| Total Assessed | 6,997 | 1,119.52 ha |

Susceptibility classes represent relative screening priorities within the assessed area, not probabilities of future crack occurrence.

## Output Maps

### LOS Deformation Velocity

![Velocity Map](data/maps/01_velocity_map.png)

### Cumulative LOS Displacement

![Displacement Map](data/maps/02_displacement_map.png)

### Temporal Coherence

![Temporal Coherence](data/maps/03_temporal_coherence.png)

### Candidate Subsidence Bowls

![Subsidence Bowls](data/maps/04_subsidence_bowls.png)

### Deformation Gradient

![Deformation Gradient](data/maps/05_deformation_gradient.png)

### Surface Crack Susceptibility

![Crack Susceptibility](data/maps/06_crack_susceptibility.png)

## Technology Stack

### Satellite Processing

- Sentinel-1 SAR
- ASF Vertex
- ASF HyP3
- MintPy
- Google Colab

### Data Analysis

- Python
- NumPy
- Pandas
- SciPy
- Rasterio
- GeoPandas
- HDF5
- Matplotlib

### Dashboard

- Streamlit
- Folium
- Plotly
- HTML and CSS

## Project Structure

```text
Raniganj-Mine-Monitor/
├── app.py
├── requirements.txt
├── README.md
└── data/
    ├── deformation_data.npz
    ├── statistics.json
    ├── detected_bowls.csv
    ├── crack_risk_summary.csv
    ├── reference_grid.json
    ├── raniganj_aoi.geojson
    └── maps/
        ├── 01_velocity_map.png
        ├── 02_displacement_map.png
        ├── 03_temporal_coherence.png
        ├── 04_subsidence_bowls.png
        ├── 05_deformation_gradient.png
        └── 06_crack_susceptibility.png
```

## Installation and Execution

Python 3.11 or 3.12 is recommended.

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
streamlit run app.py
```

Open the application at:

http://localhost:8501

The exported data folder must be available alongside app.py.

## Data Sources

- [Alaska Satellite Facility](https://asf.alaska.edu/)
- [ASF Vertex](https://search.asf.alaska.edu/)
- [ASF HyP3](https://hyp3-docs.asf.alaska.edu/)
- [MintPy](https://github.com/insarlab/MintPy)
- [Copernicus Data Space](https://dataspace.copernicus.eu/)

## Limitations

- LOS deformation is relative to the selected reference point.
- Single ascending-orbit data cannot independently resolve vertical and horizontal movement.
- Reference-point stability requires independent verification.
- Advanced atmospheric and phase-unwrapping corrections were omitted.
- Annualized velocity is based on a short observation period.
- Candidate subsidence regions require field validation.
- Crack susceptibility uses heuristic displacement-gradient and proximity scores.
- Individual surface cracks cannot be directly resolved at 40 m pixel spacing.
- The prototype does not independently track changing bowl boundaries or predict future crack occurrence.

## Future Enhancements

- Ascending and descending orbit integration.
- Extended multi-year deformation monitoring.
- Atmospheric correction and phase closure assessment.
- Integration with underground mining records.
- Ground-based validation using GNSS and field surveys.
- Temporal tracking of subsidence bowl boundaries.
- Validated machine learning models for crack prediction.

## Disclaimer

This project is developed for academic and research purposes. It is a preliminary monitoring prototype and must not be used as an operational mining safety or disaster warning system without independent validation.
python --version