# Voice Command Document Search

A speech recognition system that enables users to search for words in text documents using voice commands. The system leverages Hidden Markov Models (HMM) and Linear Predictive Coding (LPC) for speech recognition, allowing users to speak words that are then recognized and searched within a text corpus.

## Project Overview

This project implements an end-to-end voice-controlled document search system with the following key features:

- **Speech Recognition**: Real-time audio capture and recognition of spoken words
- **Document Search**: Intelligent text search with context display
- **Machine Learning**: Uses HMM models trained on speech data for word recognition
- **Audio Processing**: Advanced signal processing including LPC analysis and cepstral coefficients

## System Architecture

The system consists of three main components:

### 1. Training Module (`wordSearchTraining`)
- Generates codebooks using the LBG (Linde-Buzo-Gray) algorithm
- Trains Hidden Markov Models for speech recognition
- Processes audio samples to extract cepstral coefficients
- Creates averaged models for improved accuracy

### 2. Live Testing Module (`wordSearchLiveTesting`) 
- Real-time audio recording and processing
- Speech recognition using trained HMM models
- Document search and context display
- Interactive user interface

### 3. Testing Module (`wordSearchTesting1`)
- Model validation and testing framework
- Performance evaluation tools

## Technical Features

### Speech Processing Pipeline
1. **Audio Capture**: Real-time recording at 16kHz sample rate
2. **Preprocessing**: DC removal and normalization
3. **Feature Extraction**: 
   - Hamming windowing
   - Linear Predictive Coding (LPC) analysis
   - Cepstral coefficient computation
   - Raised sine windowing
4. **Vector Quantization**: Using LBG algorithm with Tokhura distance
5. **Pattern Recognition**: Hidden Markov Models with Baum-Welch training

### Supported Words
The current implementation recognizes these five words:
- **data**
- **job** 
- **risk**
- **law**
- **time**

## Prerequisites

- **Operating System**: Windows (uses Windows Multimedia API)
- **Compiler**: Microsoft Visual C++
- **Libraries**: 
  - Windows Multimedia API (`winmm.lib`)
  - Standard C++ libraries
- **Hardware**: Microphone for audio input

## Getting Started

### Building the Project

1. **Clone the repository**:
   ```bash
   git clone https://github.com/saikiran31415/voice-command-document-search.git
   cd voice-command-document-search
   ```

2. **Open in Visual Studio**:
   - Open `wordSearchTraining.sln` for the training module
   - Open `wordSearchLiveTesting/wordSearchLiveTesting.sln` for the live testing module

3. **Build the projects**:
   - Build in Release or Debug mode
   - Ensure all dependencies are properly linked

### Training the Models

1. **Prepare training data**:
   - Place training audio files in `wordSearchTraining/English/txt/` directory
   - Files should be named as `244101031_E_{word_index}_{file_number}.txt`
   - Each file should contain audio samples (one per line)

2. **Run training**:
   ```bash
   cd wordSearchTraining/Debug
   ./wordSearchTraining.exe
   ```

3. **Training outputs**:
   - `codevectors.txt`: Generated codebook vectors
   - `averagedModels/average_model_X.txt`: HMM models for each word
   - `universe.txt`: Combined cepstral coefficients

### Running Live Recognition

1. **Setup search document**:
   - Place your text document as `textfile.txt` in the live testing directory
   - The system will search for recognized words in this document

2. **Run the application**:
   ```bash
   cd wordSearchLiveTesting/wordSearchLiveTesting/Debug
   ./wordSearchLiveTesting.exe
   ```

3. **Usage**:
   - Select your microphone device when prompted
   - Choose option 1 to search for a word
   - Speak clearly for 3 seconds when recording starts
   - View the recognition results and document search output

## Algorithm Details

### Linear Predictive Coding (LPC)
- **Order**: 12th order LPC analysis
- **Frame Size**: 320 samples
- **Window**: Hamming window for spectral analysis
- **Features**: 12 cepstral coefficients per frame

### Vector Quantization
- **Algorithm**: LBG (Linde-Buzo-Gray)
- **Codebook Size**: 32 vectors
- **Distance Metric**: Tokhura distance with predefined weights
- **Convergence**: δ = 0.00001 threshold

### Hidden Markov Models
- **States**: 5 hidden states per model
- **Observations**: 32 observable symbols (codebook indices)
- **Training**: Baum-Welch algorithm with 1000 iterations
- **Models**: One averaged model per recognized word

## File Structure

```
voice-command-document-search/
├── wordSearchTraining/              # Training module
│   ├── wordSearchTraining.cpp       # Main training code
│   ├── codevectors.txt             # Generated codebook
│   ├── model.txt                   # Initial HMM parameters
│   ├── universe.txt                # Combined training data
│   ├── English/txt/                # Training audio files
│   ├── averagedModels/             # Trained HMM models
│   └── universe/                   # Individual word universes
├── wordSearchLiveTesting/           # Live recognition module
│   └── wordSearchLiveTesting/
│       ├── wordSearchLiveTesting.cpp # Main application
│       ├── textfile.txt            # Document to search
│       ├── input.txt               # Recorded audio buffer
│       └── averagedModels/         # Trained models (copy from training)
└── wordSearchTesting1/             # Testing framework
```

## Usage Example

1. **Start the application**
2. **Select microphone device** (e.g., Device 0)
3. **Choose option 1** to search for a word
4. **Record audio** for 3 seconds when prompted
5. **View results**:
   ```
   Recognizing the word...
   
   Probability for word data: 2.345e-156
   Probability for word job: 1.876e-142
   Probability for word risk: 3.421e-138  ← Highest probability
   Probability for word law: 8.765e-155
   Probability for word time: 5.432e-149
   
   Recognized word: risk
   
   Found 'risk' at Line 15, Column 23: risk management and customer 
   ```

## Search Features

- **Case-insensitive matching**
- **Punctuation handling**
- **Line and column number reporting**
- **Context display**: Shows the found word plus 5 following words
- **Multiple occurrence detection**

## Configuration Parameters

Key parameters that can be adjusted:

```cpp
#define FS 320               // Frame Size
#define P 12                 // LPC Order
#define K 32                 // Codebook size
#define N 5                  // HMM states
#define M 32                 // Observable symbols
#define MSL 150              // Max sequence length
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request


## Authors

- **Sai Kiran Chary Parvigari** - *Initial work* - [saikiran31415](https://github.com/saikiran31415)

