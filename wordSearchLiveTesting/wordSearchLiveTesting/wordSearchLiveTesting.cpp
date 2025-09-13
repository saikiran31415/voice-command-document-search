// wordSearchLiveTesting.cpp : Defines the entry point for the console application.
//


#include "stdafx.h"
#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <Windows.h>
#include <mmsystem.h>
#include <direct.h> 
#include <math.h>  
#include <float.h>  // For DBL_MAX
#pragma comment(lib, "winmm.lib")
using namespace std;

#define frame_size 320
#define LENGTH_WAV 16000 * 3  // 48,000 samples for 3 seconds at 16kHz
#define M_PI 3.14159265358979323846
#define FS 320               // Frame Size
#define P 12                 // LPC Order
#define MAX_SAMPLES 48000   // Maximum Samples

#define numCodeVectors 32     // Number of code vectors
#define numFeatures 12        // Number of features per vector
#define numFrames 150        

#define N 5        // Number of hidden states
#define M 32       // Number of observable symbols
#define MSL 150     // Length of the observation sequence

// Maximum number of models (for words 0-9)
#define numModels 5

#define mWordLen 100
#define buffSize 1000
#define numWords 5 // Number of words to print after the found word


short int waveIn[LENGTH_WAV];  // Array where the sound samples will be stored

double Ah[numModels][N][N];    // Transition probabilities matrix for each model
double Bh[numModels][N][M];    // Emission probabilities matrix for each model
double pih[numModels][N];       // Initial state distribution for each model
int obs[MSL];                   // Observation sequence
int T = MSL;                    // Length of the observation sequence

float samples[MAX_SAMPLES];               // Array to store audio samples
double R[P + 1];                           // Autocorrelation coefficients
double K[P + 1];                           // Reflection coefficients
double A[P + 1][P + 1];                    // LPC coefficients matrix
double E[P + 1];                          
double a[P + 1];                           // Final LPC coefficients
double c[P + 1];                           // Cepstral coefficients
double cArr[150][P];                       // 2D array to store cepstral coefficients (150 frames)

double codeVectors[numCodeVectors][numFeatures];  
double tokhuraWeights[numFeatures] = {1.0, 3.0, 7.0, 13.0, 19.0, 22.0, 25.0, 33.0, 42.0, 50.0, 56.0, 61.0};

// Function to enumerate audio input devices
void listInputDevices() {
    int numDevices = waveInGetNumDevs();
    for (int i = 0; i < numDevices; i++) {
        WAVEINCAPS caps;
        if (waveInGetDevCaps(i, &caps, sizeof(WAVEINCAPS)) == MMSYSERR_NOERROR) {
            //printf("Device %d: %s\n", i, caps.szPname);
			printf("Device %d\n", i);
        }
    }
}

void startRecord(int deviceNumber) {
    const int NUMPTS = LENGTH_WAV;
    int sampleRate = 16000;  // Sample rate

    HWAVEIN hWaveIn;
    MMRESULT result;

    WAVEFORMATEX pFormat;
    pFormat.wFormatTag = WAVE_FORMAT_PCM;
    pFormat.nChannels = 1;
    pFormat.nSamplesPerSec = sampleRate;
    pFormat.nAvgBytesPerSec = sampleRate * 2;
    pFormat.nBlockAlign = 2;
    pFormat.wBitsPerSample = 16;
    pFormat.cbSize = 0;

    result = waveInOpen(&hWaveIn, deviceNumber, &pFormat, 0L, 0L, WAVE_FORMAT_DIRECT);
    if (result != MMSYSERR_NOERROR) {
        printf("Failed to open waveform input device.\n");
        return;
    }

    WAVEHDR waveInHdr;
    waveInHdr.lpData = (LPSTR)waveIn;
    waveInHdr.dwBufferLength = NUMPTS * 2;
    waveInHdr.dwBytesRecorded = 0;
    waveInHdr.dwUser = 0L;
    waveInHdr.dwFlags = 0L;
    waveInHdr.dwLoops = 0L;
    waveInPrepareHeader(hWaveIn, &waveInHdr, sizeof(WAVEHDR));

    result = waveInAddBuffer(hWaveIn, &waveInHdr, sizeof(WAVEHDR));
    if (result != MMSYSERR_NOERROR) {
        printf("Failed to add buffer to waveform input device.\n");
        waveInClose(hWaveIn);
        return;
    }

    result = waveInStart(hWaveIn);
    if (result != MMSYSERR_NOERROR) {
        printf("Failed to start waveform input device.\n");
        waveInClose(hWaveIn);
        return;
    }

    printf("Recording for 3 seconds...\n");
    Sleep(3 * 1000);  // Wait for 3 seconds to finish recording

    waveInClose(hWaveIn);
}

// Function to save recorded samples to input.txt
void saveDataToTxt() {
    FILE* file = fopen("input.txt", "w+");
    if (!file) {
        printf("Error opening input.txt for writing.\n");
        exit(1);
    }

    for (int i = 0; i < LENGTH_WAV; i++) {
        fprintf(file, "%d\n", waveIn[i]);  // Save each sample as a line in the text file
    }

    fclose(file);
    printf("Recorded samples saved to input.txt\n");
}

// Function to calculate Tokhura distance between two vectors
double tokhuraDistance(double *x, double *y) {
    double distance = 0.0;
    for (int i = 0; i < numFeatures; i++) {
        distance += tokhuraWeights[i] * (x[i] - y[i]) * (x[i] - y[i]);
    }
    return distance;
}

// Function to load code vectors from codevectors.txt
void loadCodeVectors() {
    FILE *file = fopen("codevectors.txt", "r");
    if (file == NULL) {
        printf("Failed to open codevectors.txt\n");
        exit(1);
    }

    for (int i = 0; i < numCodeVectors; i++) {
        for (int j = 0; j < numFeatures; j++) {
            if (fscanf(file, "%lf", &codeVectors[i][j]) != 1) {
                printf("Error reading codevectors.txt\n");
                fclose(file);
                exit(1);
            }
        }
    }
    fclose(file);
}

// Function to remove DC offset from samples
void removeDc(int length) {
    if (length <= 0) {
        return;
    }

    double sum = 0.0;
    for (int i = 0; i < length; i++) {
        sum += samples[i];
    }

    double dcOffset = sum / length;

    for (int i = 0; i < length; i++) {
        samples[i] -= dcOffset;
    }
}

// Function to normalize samples
void normalizeSamples(int length) {
    double maxAmp = 0;
    for (int i = 0; i < length; i++) {
        if (fabs(samples[i]) > maxAmp) {
            maxAmp = fabs(samples[i]);
        }
    }

    if (maxAmp > 0) {
        for (int i = 0; i < length; i++) {
            samples[i] = samples[i] * (5000.0 / maxAmp);
        }
    }
}

// Function to apply Hamming window
void applyHammingWindow(double* input) {
    for (int i = 0; i < FS; i++) {
        double hamVal = 0.54 - 0.46 * cos(2 * M_PI * i / (FS - 1));
        input[i] *= hamVal;
    }
}

// Function to compute autocorrelation
void calcAutocorr(double frame[FS]) {
    for (int i = 0; i <= P; i++) {
        R[i] = 0;
        for (int j = 0; j < FS - i; j++) {
            R[i] += frame[j] * frame[j + i];
        }
    }
}

// Function to compute LPC coefficients
void computeLpc(double frame[FS]) {
    calcAutocorr(frame);  // Compute autocorrelation before using it

    E[0] = R[0];
    for (int i = 1; i <= P; i++) {
        double sum = 0;
        for (int j = 1; j < i; j++) {
            sum += A[i - 1][j] * R[i - j];
        }

        K[i] = (R[i] - sum) / E[i - 1];
        A[i][i] = K[i];

        for (int j = 1; j < i; j++) {
            A[i][j] = A[i - 1][j] - K[i] * A[i - 1][i - j];
        }

        E[i] = (1 - K[i] * K[i]) * E[i - 1];
    }

    for (int i = 0; i <= P; i++) {
        a[i] = A[P][i];
    }
}

// Function to calculate cepstral coefficients based on LPC coefficients
void computeCepstral() {
    c[1] = a[1];  // c1 = a1
    for (int i = 2; i <= P; i++) {
        double sum = 0;
        for (int k = 1; k < i; k++) {
            sum += (k * c[k] * a[i - k]) / i;
        }
        c[i] = a[i] + sum;
    }
}

// Function to apply raised sine window to cepstral coefficients
void applyRaisedSineWindow() {
    for (int i = 1; i <= P; i++) {
        double sineVal = 1 + sin((M_PI * i) / P);
        c[i] *= sineVal;
    }
}

int findNearestCodeVector(double *vector) {
    int bestIndex = 0;
    double minDistance = 1e10;

    for (int i = 0; i < numCodeVectors; i++) {
        double distance = tokhuraDistance(vector, codeVectors[i]);
        if (distance < minDistance) {
            minDistance = distance;
            bestIndex = i;
        }
    }

    return bestIndex;
}

// Forward Algorithm to calculate the probability of the observation sequence for a given model
double forwardAlgorithm(int modelIndex) {
    double alpha[MSL][N];  // Alpha matrix

    // Initialization step
    for (int i = 0; i < N; i++) {
        alpha[0][i] = pih[modelIndex][i] * Bh[modelIndex][i][obs[0]];
    }

    // Recursion step
    for (int t = 1; t < T; t++) {
        for (int j = 0; j < N; j++) {
            alpha[t][j] = 0;
            for (int i = 0; i < N; i++) {
                alpha[t][j] += alpha[t - 1][i] * Ah[modelIndex][i][j];
            }
            alpha[t][j] *= Bh[modelIndex][j][obs[t]];
        }
    }

    // Termination step
    double prob = 0;
    for (int i = 0; i < N; i++) {
        prob += alpha[T - 1][i];
    }

    return prob;
}

void readModel(const char *filename, int modelIndex) {
    FILE *file = fopen(filename, "r");
    if (!file) {
        printf("Error opening file: %s\n", filename);
        exit(1);
    }

    // Read the Ah matrix (5x5)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            fscanf(file, "%lf", &Ah[modelIndex][i][j]);
        }
    }

    // Read the Bh matrix (5x32)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < M; j++) {
            fscanf(file, "%lf", &Bh[modelIndex][i][j]);
        }
    }

    // Read the initial state probabilities (pih, 1x5)
    for (int i = 0; i < N; i++) {
        fscanf(file, "%lf", &pih[modelIndex][i]);
    }

    fclose(file);
}


// Function to clean and tokenize the word to remove punctuation
void cleanWord(char* word) {
    int i = 0, j = 0;
    // Remove punctuation from the start and end of the word
    while (word[i]) {
        if (isalnum(word[i]) || word[i] == '\'') { // Keep letters, digits, and apostrophes
            word[j++] = word[i];
        }
        i++;
    }
    word[j] = '\0'; // Null terminate the cleaned word
}

// Function to convert the word to lowercase for case-insensitive comparison
void toLowerCase(char* word) {
    for (int i = 0; word[i]; i++) {
        word[i] = tolower(word[i]);
    }
}

// Function to search for the word in the text and print it along with the next few words, line number, and column number
void searchAndPrint(const char* searchWord) {
    FILE* file = fopen("textfile.txt", "r"); // Open the textfile.txt file for reading
    if (file == NULL) {
        printf("Could not open file textfile.txt\n");
        return;
    }

    char buffer[buffSize];
    char* token;
    int lineNumber = 1;
    int found = 0;

    // Convert the search word to lowercase for case-insensitive comparison
    char searchWordLower[mWordLen];
    strcpy(searchWordLower, searchWord);
    toLowerCase(searchWordLower);

    // Process the file line by line
    while (fgets(buffer, buffSize, file) != NULL) {
        int columnNumber = 1; // To track column number
        char* originalLine = strdup(buffer); // Save the original line for later tokenization
        int lineLength = strlen(buffer); // Keep track of the line length

        // Tokenize each line and search for the word
        token = strtok(buffer, " \n"); 
        while (token != NULL) {
            char cleanedToken[mWordLen];
            strcpy(cleanedToken, token); // Copy token to avoid modifying original
            cleanWord(cleanedToken); // Clean the token (remove punctuation)

            // Convert the cleaned token to lowercase
            char tokenLower[mWordLen];
            strcpy(tokenLower, cleanedToken);
            toLowerCase(tokenLower);

            // Compare cleaned and lowercase token with the search word
            if (strcmp(tokenLower, searchWordLower) == 0) {
                found = 1;
                printf("Found '%s' at Line %d, Column %d: ", searchWord, lineNumber, columnNumber);
                printf("%s ", token);  // Print the original token (including punctuation)

                // Print the next numWords words
                char* nextToken = strtok(NULL, " \n");
                for (int i = 0; i < numWords; i++) {
                    if (nextToken != NULL) {
                        printf("%s ", nextToken);
                        nextToken = strtok(NULL, " \n");
                    } else {
                        break;
                    }
                }
                printf("\n");
            }

            columnNumber += strlen(token) + 1;  // Update column number (for space between words)
            token = strtok(NULL, " \n");
        }

        lineNumber++;
    }

    if (!found) {
        printf("Word '%s' not found in the file.\n", searchWord);
    }

    fclose(file);
}



int _tmain(int argc, _TCHAR* argv[])
{
	char words[5][100] = {
        "data", 
        "job", 
        "risk", 
        "law", 
        "time"
    };
	char searchWord[100];
	int option;
	int deviceNumber;  // Store the device number

	// List available audio input devices once
	listInputDevices();

	printf("Enter the device number to use for recording: ");
	scanf("%d", &deviceNumber);

	while (1) {
		// Ask the user for an option
		printf("\nPlease choose an option:\n");
		printf("1) Search for a word\n");
		printf("2) Exit\n");
		printf("Enter your option: ");
		scanf("%d", &option);

		if (option == 2) {
			// Exit the program
			printf("Exiting the program.\n");
			break;
		} else if (option == 1) {
			// Use the previously selected device number for recording
			startRecord(deviceNumber);

			// Save the recorded samples to input.txt
			saveDataToTxt();
			// Fixed input filename "input.txt"
			char inputFilename[] = "input.txt";

			// Open the specified input file
			FILE *file = fopen(inputFilename, "r");
			if (file == NULL) {
				printf("Failed to open %s\n", inputFilename);
				return 1;
			}

			// Read samples from the file into the array
			int sCount = 0;  // Actual number of samples read, sCount: samples count
			while (sCount < MAX_SAMPLES && fscanf(file, "%f", &samples[sCount]) == 1) {
				sCount++;
			}
			fclose(file);

			// Check if any samples were read
			if (sCount == 0) {
				printf("No samples read from %s\n", inputFilename);
				return 1;
			}

			// Remove DC offset and normalize the samples
			removeDc(sCount);
			normalizeSamples(sCount);

			// Compute LPC coefficients for each frame
			for (int frameIndex = 0; frameIndex < 150; frameIndex++) {
				// Prepare the frame
				double frame[FS];  // Local array for the current frame
				for (int j = 0; j < FS; j++) {
					frame[j] = samples[frameIndex * FS + j];
				}

				// Apply Hamming window
				applyHammingWindow(frame);

				// Compute LPC and cepstral coefficients
				computeLpc(frame);
				computeCepstral();

				// Apply raised sine window to cepstral coefficients
				applyRaisedSineWindow();

				// Store the cepstral coefficients in the 2D array cArr from index 0 to P-1
				for (int i = 1; i <= P; i++) {  // Store from c[1] to c[P] in cArr[frameIndex][0] to cArr[frameIndex][P-1]
					cArr[frameIndex][i - 1] = c[i]; 
				}
			}

			// Load code vectors from file
			loadCodeVectors();  

			// Map each frame to the nearest code vector and store in the obs array
			for (int i = 0; i < numFrames; i++) {
				obs[i] = findNearestCodeVector(cArr[i]);
			}

			// Load all 5w HMM models
			for (int digit = 0; digit < numModels; digit++) {
				char filename[100];
				sprintf(filename, "averagedModels/average_model_%d.txt", digit);
				readModel(filename, digit);
			}

			// Variables to track the highest probability and the recognized digit
			double maxProbability = -DBL_MAX;
			int recognizedDigit = -1;

			// Calculate the probability for each model and identify the one with the highest probability
			printf("\nRecognizing the word...\n\n");
			for (int digit = 0; digit < numModels; digit++) {
				double probability = forwardAlgorithm(digit);
				printf("Probability for word %s: %e\n", words[digit], probability);

				if (probability > maxProbability) {
					maxProbability = probability;
					recognizedDigit = digit;
				}
			}

			// Print recognized digit
			strcpy(searchWord, words[recognizedDigit]);  // Copy the word into the variable
			printf("\nRecognized word: %s\n", searchWord);

			// Search and print the results from the text file
			searchAndPrint(searchWord); 
		} else {
			// Invalid option handling
			printf("Invalid option. Please choose 1 or 2.\n");
		}
	}

	return 0;
}

