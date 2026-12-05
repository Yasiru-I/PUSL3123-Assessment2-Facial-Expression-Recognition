import torch
import torch.nn as nn


class DropoutCNN(nn.Module):

    def __init__(self, num_classes=7):
        super(DropoutCNN, self).__init__()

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

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # Fully connected layers with Dropout
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 128),
            nn.ReLU(),

            # Dropout regularisation
            nn.Dropout(p=0.5),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# Test the model architecture
if __name__ == "__main__":

    model = DropoutCNN()

    print("Dropout CNN Architecture:")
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