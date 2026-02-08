# AIO Lab 6 - Advanced Industrial Operations

This repository contains two comprehensive projects for Lab 6 focusing on industrial quality control and predictive maintenance using AI and statistical methods.

## 📁 Projects

### 1. Statistical Process Control (SPC) Dashboard
**Location**: `SCP_submission/`

An interactive web application for real-time Statistical Process Control analysis with advanced pattern detection and root cause analysis.

**Features**:
- Interactive control charts with automatic limit calculation
- Advanced pattern detection (runs, trends, cycles, shifts)
- Intelligent root cause analysis
- What-if scenario modeling
- Multiple data input methods (synthetic, CSV, manual)

**Quick Start**:
```bash
cd SCP_submission
pip install -r requirements.txt
streamlit run app.py
```

### 2. Vision-Based Preventive Maintenance System
**Location**: `Vision Based Preventive Maintenance submission/`

A deep learning solution for detecting defective machine parts using CNN-based image classification.

**Features**:
- Synthetic defect data generation (5 defect types)
- Custom CNN architecture optimized for defect detection
- Comprehensive evaluation metrics and visualizations
- Real-time inference system
- Interactive Streamlit interface

**Quick Start**:
```bash
cd "Vision Based Preventive Maintenance submission"
pip install -r requirements.txt
python main.py --mode complete
# OR run the Streamlit app
streamlit run streamlit_app.py
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Git

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/dharmik515/AIO-Lab_6.git
cd AIO-Lab_6
```

2. **Choose a project and install dependencies**:
```bash
# For SPC Dashboard
cd SCP_submission
pip install -r requirements.txt

# OR for Vision-Based Maintenance
cd "Vision Based Preventive Maintenance submission"
pip install -r requirements.txt
```

## 📊 Project Details

### SPC Dashboard
- **Technology**: Streamlit, Plotly, Pandas, NumPy, SciPy
- **Use Cases**: Manufacturing quality control, process monitoring, service operations
- **Key Algorithms**: 3-sigma control limits, pattern detection, autocorrelation analysis

### Vision-Based Maintenance
- **Technology**: TensorFlow, Keras, OpenCV, Scikit-learn
- **Performance**: 92-96% accuracy on synthetic data
- **Model**: Custom CNN with 4 convolutional blocks
- **Defect Types**: Scratches, cracks, corrosion, dents, stains

## 📖 Documentation

Each project contains detailed documentation:
- `SCP_submission/README.md` - Complete SPC dashboard guide
- `Vision Based Preventive Maintenance submission/README.md` - Full maintenance system documentation

## 🎯 Use Cases

### Statistical Process Control
- Monitor manufacturing dimensions
- Detect tool wear patterns
- Identify material inconsistencies
- Track service delivery metrics

### Vision-Based Maintenance
- Automated visual inspection
- Quality assurance in manufacturing
- Predictive maintenance scheduling
- Defect classification and tracking

## 🛠️ Technologies Used

- **Python**: Core programming language
- **TensorFlow/Keras**: Deep learning framework
- **Streamlit**: Web application framework
- **Plotly**: Interactive visualizations
- **OpenCV**: Computer vision operations
- **Pandas/NumPy**: Data manipulation
- **Scikit-learn**: Machine learning utilities

## 📈 Results

### SPC Dashboard
- Real-time pattern detection
- Intelligent root cause suggestions
- Interactive what-if analysis
- Export capabilities for reports

### Vision-Based Maintenance
- **Accuracy**: 92-96%
- **Precision**: 90-95%
- **Recall**: 88-94%
- **AUC-ROC**: 0.95-0.98

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📄 License

This project is open source and available for educational and commercial use.

## 👤 Author

**Dharmik**
- GitHub: [@dharmik515](https://github.com/dharmik515)

## 🙏 Acknowledgments

- TensorFlow and Keras teams
- Streamlit community
- OpenCV contributors
- Scikit-learn developers

## 📞 Support

For questions or issues:
- Open an issue on GitHub
- Check individual project READMEs
- Review troubleshooting sections

---

**Note**: The Vision-Based Maintenance system uses synthetic data for demonstration. For production deployment, train on actual machine part images from your specific manufacturing environment.
