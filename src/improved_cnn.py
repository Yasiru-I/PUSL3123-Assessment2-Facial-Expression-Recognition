import torch
import torch.nn as nn


class ImprovedCNN(nn.Module):

    def __init__(self, num_classes=7):
        super(ImprovedCNN, self).__init__()

        # Convolutional layers
        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 3 - Increased number of filters
            nn.Conv2d(64, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # Fully connected layers
        self.classifier = nn.Sequential(
            nn.Flatten(),

            # Updated input size
            nn.Linear(256 * 6 * 6, 128),

            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# Test the model architecture
if __name__ == "__main__":

    model = ImprovedCNN()

    print("Improved CNN Architecture:")
    print(model)

    # Create a dummy input image
    dummy_input = torch.randn(1, 1, 48, 48)

    output = model(dummy_input)

    print("\nInput shape:", dummy_input.shape)
    print("Output shape:", output.shape)

    total_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", total_params)