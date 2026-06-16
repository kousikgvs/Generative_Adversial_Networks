# Generative Adversarial Networks (GANs)

Generative Adversarial Networks are machine learning models that generate new data (such as images, audio, or text-like structures) that resembles real training data.

## Core Components

1. Generator
	- Takes random noise as input.
	- Produces synthetic (fake) samples.

2. Discriminator
	- Receives both real and fake samples.
	- Predicts whether each sample is real (`1`) or fake (`0`).

## Where Fake Images Come From Initially

Fake samples exist from the first step of training: the generator converts random noise into outputs. Early outputs are low quality, but they are still valid fake examples for training the discriminator.

## Standard Training Flow

1. Train the discriminator on real samples (label `1`) and fake samples from the generator (label `0`).
2. Train the generator by generating fake samples and updating it to make the discriminator classify them as real.
3. Repeat this alternating process so both networks improve together.

## Key Idea and Convergence

GAN training is adversarial: the generator tries to fool the discriminator, and the discriminator tries to detect fakes. If training converges well, the discriminator's accuracy approaches about 50%, indicating it can no longer reliably distinguish real from fake.

## Losses

- Discriminator loss
- Generator loss

Both networks can be trained from scratch or initialized from pretrained models.
