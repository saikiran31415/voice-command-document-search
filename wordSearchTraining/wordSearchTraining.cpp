// wordSearchTraining.cpp : Defines the entry point for the console application.
//

#include "stdafx.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h> // For DBL_MAX
#include <string.h>

#define mPi 3.14159265358979323846
#define FS 320               // Frame Size
#define P 12                 // LPC Order
#define maxSamples 48000     // Maximum Samples
#define maxVectors 22500    // Maximum number of vectors to read from the universe.txt each word has 30 training files, 150*30*5=22500
#define numFeatures 12       // Number of features
#define K 32                 // Target number of clusters
#define delta 0.00001        // Convergence threshold for distortion
#define epsilon 0.03         // Value used for splitting codebook

#define numCodeVectors 32     // Number of code vectors
#define numFeatures 12        // Number of features per vector
#define chunkSize 150         // Number of vectors per chunk
#define numChunks 30          // Number of chunks, number of training files per each digit

#define MS 5        // Maximum number of hidden states
#define MO 32       // Maximum number of observable symbols
#define MSL 150     // Maximum length of the observation sequence
#define numSeq 30   // Number of sequences per file
#define numFiles 5 // Number of mappings files, for 5 training words


// Global arrays for LPC and Cepstral computation
float samples[maxSamples];               // Array to store audio samples
double R[P + 1];                         // Autocorrelation coefficients
double K_coeffs[P + 1];                  // Reflection coefficients
double A[P + 1][P + 1];                  // LPC coefficients matrix
double E[P + 1];                       
double a[P + 1];                         // Final LPC coefficients
double c[P + 1];                         // Cepstral coefficients

// Global arrays for LBG algorithm
double vectors[maxVectors][numFeatures];  // Input vectors
double codebook[K][numFeatures];          // Codebook vectors
int clusterAssignments[maxVectors];       // Cluster assignments
double tokhuraWeights[numFeatures] = {1.0, 3.0, 7.0, 13.0, 19.0, 22.0, 25.0, 33.0, 42.0, 50.0, 56.0, 61.0};  // Tokhura's distance weights

double Ah[MS][MS];    // Transition probabilities matrix
double Bh[MS][MO];    // Emission probabilities matrix
double pih[MS];       // Initial state distribution
int obs[MSL];         // Observation sequence
int N, M, T;          // N = number of states, M = number of observations, T = length of the observation sequence

double alpha[MSL][MS];   // Forward probabilities
double beta[MSL][MS];    // Backward probabilities
double Y[MSL][MS];       // gamma values
double Et[MSL][MS][MS];  

double avgA[MS][MS] = {0.0};   // Averaged transition probabilities matrix
double avgB[MS][MO] = {0.0};   // Averaged emission probabilities matrix
double avgPi[MS] = {0.0};      // Averaged initial state distribution


// Function to remove DC offset from samples
void removeDc(int length) {
    if (length <= 0) return;

    double sum = 0.0;
    for (int i = 0; i < length; i++) 
		sum += samples[i];

    double dcOffset = sum / length;
    for (int i = 0; i < length; i++) 
		samples[i] -= dcOffset;
}

// Function to normalize samples
void normalize(int length) {
    double maxAmp = 0;
    for (int i = 0; i < length; i++) {
        if (fabs(samples[i]) > maxAmp) 
			maxAmp = fabs(samples[i]);
    }

    if (maxAmp > 0) {
        for (int i = 0; i < length; i++) 
			samples[i] = samples[i] * (5000.0 / maxAmp);
    }
}

// Function to apply Hamming window
void applyHammingWindow(double* input) {
    for (int i = 0; i < FS; i++) {
        double hamVal = 0.54 - 0.46 * cos(2 * mPi * i / (FS - 1));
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
    calcAutocorr(frame);

    E[0] = R[0];
    for (int i = 1; i <= P; i++) {
        double sum = 0;
        for (int j = 1; j < i; j++) sum += A[i - 1][j] * R[i - j];

        K_coeffs[i] = (R[i] - sum) / E[i - 1];
        A[i][i] = K_coeffs[i];

        for (int j = 1; j < i; j++) A[i][j] = A[i - 1][j] - K_coeffs[i] * A[i - 1][i - j];

        E[i] = (1 - K_coeffs[i] * K_coeffs[i]) * E[i - 1];
    }

    for (int i = 0; i <= P; i++) 
		a[i] = A[P][i];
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
        double sineVal = 1 + sin((mPi * i) / P);
        c[i] *= sineVal;
    }
}

// Function to calculate Tokhura's distance between two vectors
double tokhuraDistance(double *x, double *y) {
    double distance = 0.0;
    for (int i = 0; i < numFeatures; i++) {
        distance += tokhuraWeights[i] * (x[i] - y[i]) * (x[i] - y[i]);
    }
    return distance;
}

// Function to compute the centroid of a cluster
void computeCentroid(int numVectors, int clusterIdx, double *centroid) {
    int count = 0;

    for (int i = 0; i < numFeatures; i++) 
		centroid[i] = 0.0;

    for (int i = 0; i < numVectors; i++) {
        if (clusterAssignments[i] == clusterIdx) {
            for (int j = 0; j < numFeatures; j++) 
				centroid[j] += vectors[i][j];
            count++;
        }
    }

    if (count > 0) {
        for (int i = 0; i < numFeatures; i++) 
			centroid[i] /= count;
    }
}

// Function to perform the k-means algorithm
void kMeans(int numVectors, int codebookSize) {
    int iterations = 0;
    double distortion = 0.0;
    double prevDistortion = 0.0;
    double centroids[K][numFeatures];

    do {
        prevDistortion = distortion;
        distortion = 0.0;

        // Step 1: Assign vectors to closest codebook vector
        for (int i = 0; i < numVectors; i++) {
            double minDistance = tokhuraDistance(vectors[i], codebook[0]);
            int closestCodebookIdx = 0;

            for (int j = 1; j < codebookSize; j++) {
                double distance = tokhuraDistance(vectors[i], codebook[j]);
                if (distance < minDistance) {
                    minDistance = distance;
                    closestCodebookIdx = j;
                }
            }
            clusterAssignments[i] = closestCodebookIdx;
            distortion += minDistance;
        }

        // Step 2: Recompute centroids for each cluster
        for (int i = 0; i < codebookSize; i++) {
            computeCentroid(numVectors, i, centroids[i]);
        }

        // Update codebook vectors with new centroids
        for (int i = 0; i < codebookSize; i++) {
            for (int j = 0; j < numFeatures; j++) {
                codebook[i][j] = centroids[i][j];
            }
        }

        distortion /= numVectors;
        iterations++;
    } while (fabs(distortion - prevDistortion) > delta);

    printf("\nafter convergence in kmeans, codebook vectors are:\n");
    for (int i = 0; i < codebookSize; i++) {
        printf("Codebook Vector %d: ", i + 1);
        for (int j = 0; j < numFeatures; j++) {
            printf("%lf ", codebook[i][j]);
        }
        printf("\n");
    }

    printf("\nConverged after %d iterations with final distortion: %lf\n", iterations, distortion);
}

// Function to split the codebook for LBG algorithm
void splitCodebook(int codebookSize) {
    double temp[K][numFeatures];
    int newcodebookSize = 2 * codebookSize;

    for (int i = 0; i < codebookSize; i++) {
        for (int j = 0; j < numFeatures; j++) {
            temp[2 * i][j] = codebook[i][j] * (1 + epsilon);
            temp[2 * i + 1][j] = codebook[i][j] * (1 - epsilon);
        }
    }

    for (int i = 0; i < newcodebookSize; i++) {
        for (int j = 0; j < numFeatures; j++) {
            codebook[i][j] = temp[i][j];
        }
    }
}

// Function to initialize the codebook with the centroid of the input vectors
void lbgInitialization(int numVectors) {
    double x[numFeatures];
    for (int i = 0; i < numFeatures; i++) 
		x[i] = 0.0;

    for (int i = 0; i < numFeatures; i++) {
        for (int j = 0; j < numVectors; j++) 
			x[i] += vectors[j][i];
        x[i] = x[i] / numVectors;
    }

    printf("\nCentroid of the universe is:\n");
    for (int i = 0; i < numFeatures; i++) {
        codebook[0][i] = x[i];
        printf("%lf ", x[i]);
    }
    printf("\n");
}

// Function to perform the LBG algorithm
void lbgAlgorithm(int numVectors) {
    lbgInitialization(numVectors);
    int codebookSize = 1;
    int m = 0;

    while (codebookSize < K) {
        splitCodebook(codebookSize);
        m++;
        codebookSize *= 2;

        printf("\n\nAfter split %d, codevectors are:\n", m);
        for (int i = 0; i < codebookSize; i++) {
            printf("Codebook Vector %d: ", i + 1);
            for (int j = 0; j < numFeatures; j++) {
                printf("%lf ", codebook[i][j]);
            }
            printf("\n");
        }

        kMeans(numVectors, codebookSize);
    }
}


// Function to read the input vectors (cepstral coefficients) from universe.txt
int readTxt(const char *filename) {
    FILE *file = fopen(filename, "r");
    if (file == NULL) {
        printf("Failed to open %s\n", filename);
        return -1;
    }

    int numVectors = 0;
    while (fscanf(file, "%lf", &vectors[numVectors][0]) == 1) {
        for (int i = 1; i < numFeatures; i++) {
            fscanf(file, "%lf", &vectors[numVectors][i]);
        }
        numVectors++;
    }

    fclose(file);
    printf("Read %d vectors from %s\n", numVectors, filename);
    return numVectors;
}

// Function to save the final codebook
void saveCodebook(const char *filename, int codebookSize) {
    FILE *file = fopen(filename, "w");
    if (file == NULL) {
        printf("Failed to open %s\n", filename);
        return;
    }

    for (int i = 0; i < codebookSize; i++) {
        for (int j = 0; j < numFeatures; j++) {
            fprintf(file, "%lf ", codebook[i][j]);
        }
        fprintf(file, "\n");
    }

    fclose(file);
    printf("Codebook saved to %s\n", filename);
}

// Function to load codevectors from codevectors.txt
void loadCodeVectors(double codeVectors[numCodeVectors][numFeatures]) {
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

// Function to load a chunk of 150 vectors from a universe file
int loadChunk(FILE *file, double chunk[chunkSize][numFeatures]) {
    int count = 0;
    for (int i = 0; i < chunkSize; i++) {
        for (int j = 0; j < numFeatures; j++) {
            if (fscanf(file, "%lf", &chunk[i][j]) != 1) {
                return count; // Return the number of vectors read if fewer than chunkSize
            }
        }
        count++;
    }
    return count;
}

// Function to find the nearest code vector index for a given vector
int findNearestCodeVector(double *vector, double codeVectors[numCodeVectors][numFeatures]) {
    int bestIndex = 0;
    double minDistance = DBL_MAX;

    for (int i = 0; i < numCodeVectors; i++) {
        double distance = tokhuraDistance(vector, codeVectors[i]);
        if (distance < minDistance) {
            minDistance = distance;
            bestIndex = i;
        }
    }

    return bestIndex;
}

// Function to process a universe file and output mappings
void processUniverseFile(char *inputFilename, char *outputFilename, double codeVectors[numCodeVectors][numFeatures]) {
    FILE *inputFile = fopen(inputFilename, "r");
    if (inputFile == NULL) {
        printf("Failed to open %s\n", inputFilename);
        exit(1);
    }

    FILE *outputFile = fopen(outputFilename, "w");
    if (outputFile == NULL) {
        printf("Failed to open %s\n", outputFilename);
        fclose(inputFile);
        exit(1);
    }

    double chunk[chunkSize][numFeatures];
    int vectorsRead;

    // Process each chunk of 150 vectors
    for (int chunkIndex = 0; chunkIndex < numChunks; chunkIndex++) {
        vectorsRead = loadChunk(inputFile, chunk);
        if (vectorsRead < chunkSize) {
            printf("Unexpected number of vectors read from %s\n", inputFilename);
            break;
        }

        // Map each vector in the chunk to the nearest code vector
        for (int i = 0; i < chunkSize; i++) {
            int nearestIndex = findNearestCodeVector(chunk[i], codeVectors);
            fprintf(outputFile, "%d ", nearestIndex);
        }
        fprintf(outputFile, "\n");
    }

    fclose(inputFile);
    fclose(outputFile);
    printf("Mappings for %s saved to %s\n", inputFilename, outputFilename);
}

// Function to read the Ah, Bh, and pih matrices from a file
void readModel(const char *filename) {
    FILE *file = fopen(filename, "r");
    if (!file) {
        printf("Error opening file: %s\n", filename);
        exit(1);
    }

    fscanf(file, "%d %d", &N, &M);

    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            fscanf(file, "%lf", &Ah[i][j]);

    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++)
            fscanf(file, "%lf", &Bh[i][j]);

    for (int i = 0; i < N; i++)
        fscanf(file, "%lf", &pih[i]);

    fclose(file);
}

// Function to read a single observation sequence from the file
void readObservationSequence(FILE *file) {
    T = 0;
    for (int i = 0; i < MSL; i++) {
        if (fscanf(file, "%d", &obs[i]) == EOF) {
            break; 
        }
        T++; // Increment the length of the observation sequence
    }

    //// Ensure T does not exceed MSL
    //if (T > MSL) {
    //    printf("Warning: More than %d observations read. Truncating.\n", MSL);
    //    T = MSL;
    //}
}

// Function to write the re-estimated model to a file
void writeModel(FILE *file) {
    fprintf(file, "\nRe-estimated Ah matrix:\n");
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            fprintf(file, "%e ", Ah[i][j]);
        }
        fprintf(file, "\n");
    }

    fprintf(file, "\nRe-estimated Bh matrix:\n");
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < M; j++) {
            fprintf(file, "%e ", Bh[i][j]);
        }
        fprintf(file, "\n");
    }

    fprintf(file, "\nRe-estimated pih vector:\n");
    for (int i = 0; i < N; i++) {
        fprintf(file, "%e ", pih[i]); 
    }
    fprintf(file, "\n");
}

// Function to reset the average models to zero
void resetAvgArrays() {
    for (int i = 0; i < N; i++) {
        avgPi[i] = 0.0;
        for (int j = 0; j < N; j++) {
            avgA[i][j] = 0.0;
        }
        for (int j = 0; j < M; j++) {
            avgB[i][j] = 0.0;
        }
    }
}

// Forward Algorithm to calculate the alpha matrix
void forwardAlgorithm() {
    // Initialization step
    for (int i = 0; i < N; i++) {
        alpha[0][i] = pih[i] * Bh[i][obs[0]];
    }

    // Recursion step
    for (int t = 1; t < T; t++) {
        for (int j = 0; j < N; j++) {
            alpha[t][j] = 0;
            for (int i = 0; i < N; i++) {
                alpha[t][j] += alpha[t - 1][i] * Ah[i][j];
            }
            alpha[t][j] *= Bh[j][obs[t]];
        }
    }
}

// Backward Algorithm to calculate the beta matrix
void backwardAlgorithm() {
    // Initialization step
    for (int i = 0; i < N; i++) {
        beta[T - 1][i] = 1.0;
    }

    // Recursion step
    for (int t = T - 2; t >= 0; t--) {
        for (int i = 0; i < N; i++) {
            beta[t][i] = 0;
            for (int j = 0; j < N; j++) {
                beta[t][i] += Ah[i][j] * Bh[j][obs[t + 1]] * beta[t + 1][j];
            }
        }
    }
}

// Function to calculate Et matrix
void computeEt() {
    for (int t = 0; t < T - 1; t++) {
        double den = 0.0;
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                den += alpha[t][i] * Ah[i][j] * Bh[j][obs[t + 1]] * beta[t + 1][j];
            }
        }

        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                Et[t][i][j] = (alpha[t][i] * Ah[i][j] * Bh[j][obs[t + 1]] * beta[t + 1][j]) / den;
            }
        }
    }
}

// Function to calculate Y matrix
void computeY() {
    for (int t = 0; t < T - 1; t++) {
        for (int i = 0; i < N; i++) {
            Y[t][i] = 0.0;
            for (int j = 0; j < N; j++) {
                Y[t][i] += Et[t][i][j];
            }
        }
    }

    double den = 0.0;
    for (int i = 0; i < N; i++) {
        den += alpha[T - 1][i];
    }
    for (int i = 0; i < N; i++) {
        Y[T - 1][i] = alpha[T - 1][i] / den;
    }
}

// Re-estimate Ah, Bh, and pih
void reEstimateModel() {
    // Re-estimate pih
    for (int i = 0; i < N; i++) {
        pih[i] = Y[0][i];
    }

    // Re-estimate Ah
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            double num = 0.0;
            double den = 0.0;
            for (int t = 0; t < T - 1; t++) {
                num += Et[t][i][j];
                den += Y[t][i];
            }
            Ah[i][j] = num / den;
        }
    }

    // Re-estimate Bh
    for (int i = 0; i < N; i++) {
        for (int k = 0; k < M; k++) {
            double num = 0.0;
            double den = 0.0;
            for (int t = 0; t < T; t++) {
                if (obs[t] == k) {
                    num += Y[t][i];
                }
                den += Y[t][i];
            }
            Bh[i][k] = num / den;

            // If Bh[i][k] falls below 1e-30, set it to 1e-30
            if (Bh[i][k] < 1e-30) {
                Bh[i][k] = 1e-30;
            }
        }
    }
}

// Baum-Welch Algorithm
void baumWelch(int iterations) {
    for (int i = 0; i < iterations; i++) {
        forwardAlgorithm();
        backwardAlgorithm();
        computeEt();
        computeY();
        reEstimateModel();
    }
}

// Main function
int _tmain(int argc, _TCHAR* argv[]) {
    // Step 1: Cepstral Coefficient Calculation
    FILE *universeFile = fopen("universe.txt", "w");
    if (universeFile == NULL) {
        printf("Failed to open universe.txt for writing\n");
        return 1;
    }

    for (int digit = 0; digit <= 4; digit++) { //5 words, digit i means ith word
        char universeDigitFilename[100];
        sprintf(universeDigitFilename, "universe/universe_%d.txt", digit);
        FILE *universeDigitFile = fopen(universeDigitFilename, "w");
        if (universeDigitFile == NULL) {
            printf("Failed to open %s for writing\n", universeDigitFilename);
            return 1;
        }

        for (int fileIndex = 1; fileIndex <= 30; fileIndex++) { // 30 training files
            char inputFilename[100];
            sprintf(inputFilename, "English/txt/244101031_E_%d_%d.txt", digit, fileIndex);
            FILE *file = fopen(inputFilename, "r");
            if (file == NULL) {
                printf("Failed to open %s\n", inputFilename);
                continue;
            }

            int N = 0;  // Number of samples
            while (N < maxSamples && fscanf(file, "%f", &samples[N]) == 1) N++;

            fclose(file);
            if (N == 0) {
                printf("No samples read from %s\n", inputFilename);
                continue;
            }

            removeDc(N);
            normalize(N);
            int numFrames = N / FS;

            for (int frameIndex = 0; frameIndex < numFrames; frameIndex++) {
                double frame[FS];
                for (int j = 0; j < FS; j++) frame[j] = samples[frameIndex * FS + j];

                applyHammingWindow(frame);
                computeLpc(frame);
                computeCepstral();
                applyRaisedSineWindow();

                for (int i = 1; i <= P; i++) {
                    fprintf(universeFile, "%lf ", c[i]);
                    fprintf(universeDigitFile, "%lf ", c[i]);
                }
                fprintf(universeFile, "\n");
                fprintf(universeDigitFile, "\n");
            }
        }

        fclose(universeDigitFile);
        printf("Cepstral coefficients for word %d saved to %s\n", digit, universeDigitFilename);
    }

    fclose(universeFile);
    printf("All cepstral coefficients saved to universe.txt\n");

    // Step 2: LBG Algorithm to Generate Codebook
    int numVectors = readTxt("universe.txt");
    if (numVectors <= 0) {
        fprintf(stderr, "Failed to read data from universe.txt.\n");
        return 1;
    }

    lbgAlgorithm(numVectors);
    saveCodebook("codevectors.txt", K);

	//Step 3: Finding the observation sequences
	double codeVectors[numCodeVectors][numFeatures];
    loadCodeVectors(codeVectors);

    // Process each universe file from universe_0.txt to universe_4.txt
    for (int digit = 0; digit <= 4; digit++) {
        char inputFilename[100], outputFilename[100];
        sprintf(inputFilename, "universe/universe_%d.txt", digit);
        sprintf(outputFilename, "mappings/mappings_%d.txt", digit);
        processUniverseFile(inputFilename, outputFilename, codeVectors);
    }

	// Step 4: Generating the averaged models
	 // Load initial model from model.txt
    readModel("model.txt");

    // Arrays to store the original values of A, B, and pi
    double originalA[MS][MS], originalB[MS][MO], originalPi[MS];

    // Copy initial values to original arrays
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            originalA[i][j] = Ah[i][j];
        }
        for (int j = 0; j < M; j++) {
            originalB[i][j] = Bh[i][j];
        }
        originalPi[i] = pih[i];
    }

    // Process each mappings file (one per word)
    for (int fileIdx = 0; fileIdx < numFiles; fileIdx++) {
        char inputFileName[100], avgFileName[100];
        sprintf(inputFileName, "mappings/mappings_%d.txt", fileIdx);
        sprintf(avgFileName, "averagedModels/average_model_%d.txt", fileIdx); // For the final averaged model for each word

        FILE *inputFile = fopen(inputFileName, "r");

        if (!inputFile) {
            printf("Error opening file: %s\n", inputFileName);
            continue; // Skip this file if it cannot be opened
        }

        
        resetAvgArrays();

        // Process multiple observation sequences from the input file
        int sequenceCount = 0;
        while (1) {
            readObservationSequence(inputFile);  // Read one sequence from the file

            // Break if the observation sequence length (T) is zero, indicating EOF or an incomplete read
            if (T == 0) {
                break;
            }

            // Run Baum-Welch on this sequence
            baumWelch(1000);

            // Accumulate the model parameters for averaging
            for (int i = 0; i < N; i++) {
                avgPi[i] += pih[i];
                for (int j = 0; j < N; j++) {
                    avgA[i][j] += Ah[i][j];
                }
                for (int j = 0; j < M; j++) {
                    avgB[i][j] += Bh[i][j];
                }
            }

            // Increment the sequence count
            sequenceCount++;

            // Restore the original model parameters for the next iteration
            for (int i = 0; i < N; i++) {
                pih[i] = originalPi[i];
                for (int j = 0; j < N; j++) {
                    Ah[i][j] = originalA[i][j];
                }
                for (int j = 0; j < M; j++) {
                    Bh[i][j] = originalB[i][j];
                }
            }
        }

        fclose(inputFile);

        // Calculate the average model for the word (fileIdx)
        for (int i = 0; i < N; i++) {
            avgPi[i] /= numSeq;
            for (int j = 0; j < N; j++) {
                avgA[i][j] /= numSeq;
            }
            for (int j = 0; j < M; j++) {
                avgB[i][j] /= numSeq;
            }
        }

        // Write the averaged model to an output file for the word
        FILE *avgFile = fopen(avgFileName, "w");
        if (!avgFile) {
            printf("Error opening file: %s\n", avgFileName);
            continue;
        }

        //fprintf(avgFile, "Averaged A matrix:\n");
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                fprintf(avgFile, "%e ", avgA[i][j]);
            }
            fprintf(avgFile, "\n");
        }

        //fprintf(avgFile, "\nAveraged B matrix:\n");
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < M; j++) {
                fprintf(avgFile, "%e ", avgB[i][j]);
            }
            fprintf(avgFile, "\n");
        }

        //fprintf(avgFile, "\nAveraged pi vector:\n");
        for (int i = 0; i < N; i++) {
            fprintf(avgFile, "%e ", avgPi[i]);
        }
        fprintf(avgFile, "\n");

        fclose(avgFile);
		printf("\naverage_model_%d is written to %s",fileIdx, avgFileName);
    }

    return 0;
}



