// wordSearchTesting1.cpp : Defines the entry point for the console application.
//

#include "stdafx.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>  
#include <float.h>  // For DBL_MAX

#define M_PI 3.14159265358979323846
#define FS 320               // Frame Size
#define P 12                 // LPC Order
#define MAX_SAMPLES 48000   // Maximum Samples

#define numCodeVectors 32     // Number of code vectors
#define numFeatures 12        // Number of features per vector
#define numFrames 150         // Number of frames

#define N 5        // Number of hidden states
#define M 32       // Number of observable symbols
#define MSL 150     // Length of the observation sequence

// Maximum number of models (for 9 words)
#define numModels 5

double Ah[numModels][N][N];    // Transition probabilities matrix for each model
double Bh[numModels][N][M];    // Emission probabilities matrix for each model
double pih[numModels][N];      // Initial state distribution for each model
int obs[MSL];                  // Observation sequence
int T = MSL;                   // Length of the observation sequence

float samples[MAX_SAMPLES];               // Array to store audio samples
double R[P + 1];                           // Autocorrelation coefficients
double K[P + 1];                           // Reflection coefficients
double A[P + 1][P + 1];                    // LPC coefficients matrix
double E[P + 1];                           
double a[P + 1];                           // Final LPC coefficients
double c[P + 1];                           // Cepstral coefficients
double cArr[150][P];                       // 2D array to store cepstral coefficients (150 frames)

double codeVectors[numCodeVectors][numFeatures];  
//int obs[numFrames]; 
double tokhuraWeights[numFeatures] = {1.0, 3.0, 7.0, 13.0, 19.0, 22.0, 25.0, 33.0, 42.0, 50.0, 56.0, 61.0};

// Variables for accuracy
int correctPredictions[numModels] = {0};   // Correct predictions per digit
int totalPredictions[numModels] = {0};     // Total predictions per digit
int totalCorrectPredictions = 0;           // Total correct predictions
int totalPredictionsOverall = 0;           // Total predictions overall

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
void normalize(int length) {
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
    c[1] = a[1];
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

    // Induction step
    for (int t = 1; t < T; t++) {
        for (int j = 0; j < N; j++) {
            alpha[t][j] = 0;
            for (int i = 0; i < N; i++) {
                alpha[t][j] += alpha[t - 1][i] * Ah[modelIndex][i][j];
            }
            alpha[t][j] *= Bh[modelIndex][j][obs[t]];
        }
    }

    // Termination step: sum the probabilities from the final step
    double ans = 0;
    for (int i = 0; i < N; i++) {
        ans += alpha[T - 1][i];
    }

    return ans;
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

    // Read the pih matrix (1x5)
    for (int i = 0; i < N; i++) {
        fscanf(file, "%lf", &pih[modelIndex][i]);
    }

    fclose(file);
}

void loadModels() {
    for (int i = 0; i < numModels; i++) {
        char filename[100];
        sprintf(filename, "averagedModels/average_model_%d.txt", i);
        readModel(filename, i);
    }
}

int recognizeDigit() {
    double maxProb = -1;
    int bestModel = -1;

    for (int i = 0; i < numModels; i++) {
        double prob = forwardAlgorithm(i);
        if (prob > maxProb) {
            maxProb = prob;
            bestModel = i;
        }
    }

    return bestModel;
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

	loadCodeVectors();
    loadModels();

    // Outer loop for 'i' from 0 to 9
    for (int i = 0; i <= 4; i++) {
        // Inner loop for fileNum from 31 to 40
        for (int fileNum = 31; fileNum <= 40; fileNum++) {
            char filename[100];
            sprintf(filename, "testingFiles/244101031_E_%d_%d.txt", i, fileNum);

            FILE *file = fopen(filename, "r");
            if (!file) {
                printf("Error opening input file: %s\n", filename);
                continue;
            }

            int numSamples = 0;
            while (fscanf(file, "%f", &samples[numSamples]) != EOF && numSamples < MAX_SAMPLES) {
                numSamples++;
            }
            fclose(file);

            removeDc(numSamples);
            normalize(numSamples);

            int frameIndex = 0;
            for (int i = 0; i < numSamples && frameIndex < numFrames; i += FS) {
                double frame[FS];
                for (int j = 0; j < FS; j++) {
                    frame[j] = samples[i + j];
                }

                applyHammingWindow(frame);
                computeLpc(frame);
                computeCepstral();
                applyRaisedSineWindow();

                for (int j = 0; j < P; j++) {
                    cArr[frameIndex][j] = c[j + 1];
                }

                frameIndex++;
            }

            for (int i = 0; i < numFrames; i++) {
                obs[i] = findNearestCodeVector(cArr[i]);
            }

            int recognizedDigit = recognizeDigit();
            printf("Recognized word for file %s: %s\n", filename, words[recognizedDigit]);

            // Update accuracy counters
            totalPredictions[i]++;  // Increment total predictions for this digit
            totalPredictionsOverall++;  // Increment total overall predictions
            if (recognizedDigit == i) {
                correctPredictions[i]++;  // Correct prediction for this digit
                totalCorrectPredictions++;  // Correct overall prediction
            }
        }
        printf("\n");
    }

    // Print accuracy for each word
    for (int i = 0; i <= 4; i++) {
        double accuracy = (double) correctPredictions[i] / totalPredictions[i] * 100;
        printf("Accuracy for word %s: %.2f%% (%d correct out of %d)\n", words[i], accuracy, correctPredictions[i], totalPredictions[i]);
    }

    // Print overall accuracy
    double overallAccuracy = (double) totalCorrectPredictions / totalPredictionsOverall * 100;
    printf("Overall accuracy: %.2f%% (%d correct out of %d)\n", overallAccuracy, totalCorrectPredictions, totalPredictionsOverall);
	return 0;
}



