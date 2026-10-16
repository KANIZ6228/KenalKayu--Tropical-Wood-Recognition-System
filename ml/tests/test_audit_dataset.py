from PIL import Image

from ml.audit_dataset import laplacian_variance, perceptual_hash


def test_perceptual_hash_is_stable_for_same_image():
    image = Image.new("L", (16, 16), color=128)

    assert perceptual_hash(image) == perceptual_hash(image.copy())


def test_perceptual_hash_changes_for_different_images():
    plain = Image.new("L", (16, 16), color=0)
    bright = Image.new("L", (16, 16), color=255)

    assert perceptual_hash(plain) != perceptual_hash(bright)


def test_laplacian_variance_is_higher_for_edges():
    plain = Image.new("L", (32, 32), color=128)
    edge = Image.new("L", (32, 32), color=0)
    for x in range(16, 32):
        for y in range(32):
            edge.putpixel((x, y), 255)

    assert laplacian_variance(edge) > laplacian_variance(plain)
