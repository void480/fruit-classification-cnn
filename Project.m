clear;

% Define the dataset folder
datasetPath = 'Desktop\DataSetTraining'; % Extract folder "DataSet" from desktop

datasetPath_test = 'Desktop\DataSetTest';

% Create an image datastore, with following settings
imds = imageDatastore(datasetPath, ... %specifies folder and downlofrrad images with its labels
    'IncludeSubfolders', true, ...  %checks subfolders in DataSet
    'LabelSource', 'foldernames');%labels images based on folder name

imds_test = imageDatastore(datasetPath_test, ... %specifies folder and download images with its labels
    'IncludeSubfolders', true, ...  %checks subfolders in DataSet
    'LabelSource', 'foldernames');

% Split the dataset into training (80%) and testing (20%) sets
[trainData, testData] = splitEachLabel(imds, 0.8, 'randomized');

% Define the input size for the CNN
inputSize = [200 200 3]; % RGB images

% Create augmented datastores for resizing to make sure that CNN will
% reseive correct size images
augTrainData = augmentedImageDatastore(inputSize, trainData); %training_data images rezied 
augTestData = augmentedImageDatastore(inputSize, testData); %testing_data images rezied

TestAugTestData = augmentedImageDatastore(inputSize, imds_test);

% Define the network architecture
layers = [
    imageInputLayer(inputSize)                      % An image input layer inputs 2-D images to a neural network and applies data normalization.
    convolution2dLayer(3, 16, 'Padding', 'same')    % 16 filters of size 3x3
    batchNormalizationLayer                         % Batch normalizes the activations to stabilize training and reduce overfitting.
    reluLayer                                       % Activation function NEED TO CHECK
    maxPooling2dLayer(2, 'Stride', 2)% Down-sampling NEED TO CHECK
                    
    convolution2dLayer(3, 32, 'Padding', 'same')    % 16 filters of size 3x3
    batchNormalizationLayer                         % Batch normalizes the activations to stabilize training and reduce overfitting.
    reluLayer                                       % Activation function NEED TO CHECK
    maxPooling2dLayer(2, 'Stride', 2) 

    convolution2dLayer(3, 64, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)

    fullyConnectedLayer(numel(categories(trainData.Labels))) % One neuron per class
    softmaxLayer                                   % Softmax layer for probabilities
    classificationLayer                            % Classification output layer
];

% Define training options
options = trainingOptions('sgdm', ...
    'InitialLearnRate', 0.01, ...
    'MaxEpochs', 50, ...
    'MiniBatchSize', 16, ...
    'Shuffle', 'every-epoch', ...
    'Plots', 'training-progress', ...
    'ValidationData', augTestData, ...
    'ValidationFrequency', 20, ...
    'Verbose', true);

% Train the network
net = trainNetwork(augTrainData, layers, options);

% Predict labels for test data
predictedLabels = classify(net, TestAugTestData);
trueLabels = imds_test.Labels;

% Calculate accuracy
accuracy = mean(predictedLabels == trueLabels);
disp(['Test Accuracy: ', num2str(accuracy * 100), '%']);

% Save the trained network
save('trainedModel.mat', 'net');

% Plot the confusion matrix
plotconfusion(trueLabels, predictedLabels);

img = imread('Desktop\Test_banana.jpg'); %download the image from computer

% Resize the image to match the input size of the network
resizedImg = imresize(img, inputSize(1:2)); % Only width and height

% Predict the label for the image
predictedLabel = classify(net, resizedImg);

% Display the image with the predicted label
figure;
imshow(resizedImg);
title(['Predicted Class: ', char(predictedLabel)]); %Put the class name as title
disp(['Predicted Class: ', char(predictedLabel)]); %display in terminal what in brackets

