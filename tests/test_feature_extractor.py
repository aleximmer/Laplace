import copy
import pickle

import pytest
import torch
import torch.nn as nn
import torchvision.models as models

from laplace.utils import FeatureExtractor
from laplace.utils.feature_extractor import FeatureReduction
from tests.utils import ScaledModel


class CNN(nn.Module):
    def __init__(self, num_classes):
        nn.Module.__init__(self)
        self.conv1 = nn.Sequential(
            # Input shape (3, 64, 64)
            nn.Conv2d(
                in_channels=3, out_channels=6, kernel_size=5, stride=1, padding=2
            ),
            # Output shape (6, 60, 60)
            nn.ReLU(),
            # Output shape (6, 30, 30)
            nn.MaxPool2d(kernel_size=2),
        )

        self.fc = nn.Sequential(
            nn.Linear(in_features=16 * 16 * 16, out_features=300),
            nn.ReLU(),
            nn.Linear(in_features=300, out_features=84),
            nn.ReLU(),
            nn.Linear(in_features=84, out_features=num_classes),
        )

        self.conv2 = nn.Sequential(
            # Input shape (6, 30, 30)
            nn.Conv2d(
                in_channels=6, out_channels=16, kernel_size=5, stride=1, padding=2
            ),
            # Output shape (16, 26, 26)
            nn.ReLU(),
            # Output shape (16, 13, 13)
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size()[0], -1)
        x = self.fc(x)
        return x


def get_model(model_name):
    if model_name == "resnet18":
        model = models.resnet18()
    elif model_name == "alexnet":
        model = models.alexnet()
    elif model_name == "vgg16":
        model = models.vgg16()
    elif model_name == "squeezenet":
        model = models.squeezenet1_0()
    elif model_name == "densenet":
        model = models.densenet161()
    elif model_name == "inception":
        model = models.inception_v3(init_weights=True)
    elif model_name == "googlenet":
        model = models.googlenet(init_weights=True)
    elif model_name == "shufflenet":
        model = models.shufflenet_v2_x1_0()
    elif model_name == "mobilenet_v2":
        model = models.mobilenet_v2()
    elif model_name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large()
    elif model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small()
    elif model_name == "resnext50_32x4d":
        model = models.resnext50_32x4d()
    elif model_name == "wide_resnet50_2":
        model = models.wide_resnet50_2()
    elif model_name == "mnasnet":
        model = models.mnasnet1_0()
    elif model_name == "switchedCNN":
        model = CNN(10)
    elif model_name == "sequential":
        model = nn.Sequential(
            nn.Conv2d(3, 6, 3, 1, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(6 * 64 * 64, 10),
            nn.ReLU(),
            nn.Linear(10, 10),
        )
    else:
        raise ValueError(f"{model_name} is not supported.")
    return model


@torch.no_grad()
def test_feature_extractor():
    # all torchvision classifcation models but 'squeezenet' (no linear last layer)
    # + model where modules are initilaized in wrong order + nn.Sequential model
    model_names = [
        "resnet18",
        "alexnet",
        "vgg16",
        "densenet",
        "inception",
        "googlenet",
        "shufflenet",
        "mobilenet_v2",
        "mobilenet_v3_large",
        "mobilenet_v3_small",
        "resnext50_32x4d",
        "wide_resnet50_2",
        "mnasnet",
        "switchedCNN",
        "sequential",
    ]

    # to test the last_layer_name argument
    # last_layer_names = ['fc', 'classifier.6', 'classifier.6', 'classifier', 'fc',
    #                     'fc', 'fc', 'classifier.1', 'classifier.3', 'classifier.3',
    #                     'fc', 'fc', 'classifier.1', 'fc.4', '5']

    for model_name in model_names:
        # generate random test input
        if model_name == "inception":
            x = torch.randn(1, 3, 299, 299)
        else:
            x = torch.randn(1, 3, 64, 64)

        model = get_model(model_name)
        model.eval()

        # extract features and get output
        feature_extractor = FeatureExtractor(model)
        out, features = feature_extractor.forward_with_features(x)

        # test if it worked
        last_layer = feature_extractor.last_layer
        out2 = last_layer(features)
        assert (out == out2).all().item()


@torch.no_grad()
@pytest.mark.parametrize("reduction", [r.value for r in FeatureReduction] + [None])
@pytest.mark.parametrize("additional_dims", [tuple(), (7,), (7, 8, 9)])
def test_multidim_features(reduction, additional_dims):
    BATCH_SIZE = 6
    IN_DIM = 5
    HIDDEN_DIM = 10
    OUT_DIM = 2
    EXPECTED_FEATS_SHAPE = (BATCH_SIZE, HIDDEN_DIM)

    model = nn.Sequential(
        nn.Linear(IN_DIM, HIDDEN_DIM),
        nn.ReLU(),
        nn.Linear(HIDDEN_DIM, OUT_DIM),
    ).eval()

    X = torch.randn(BATCH_SIZE, *(additional_dims), IN_DIM)
    out = model(X)
    assert out.shape == (BATCH_SIZE, *(additional_dims), OUT_DIM)

    feature_extractor = FeatureExtractor(model, feature_reduction=reduction)
    out, feats = feature_extractor.forward_with_features(X)

    if reduction is None:
        assert feats.shape == (BATCH_SIZE, *(additional_dims), HIDDEN_DIM)
    else:
        assert feats.shape == EXPECTED_FEATS_SHAPE


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("known_last_layer", [False, True])
def test_load_legacy_feature_extractor_state_dict(nested, known_last_layer):
    model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
    extractor = FeatureExtractor(
        model, last_layer_name="2" if known_last_layer else None
    )
    wrapper = nn.Sequential(extractor) if nested else extractor
    prefix = "0." if nested else ""

    expected = {key: value.clone() for key, value in wrapper.state_dict().items()}
    legacy = dict(expected)
    for name in model[2].state_dict():
        legacy[f"{prefix}last_layer.{name}"] = expected[
            f"{prefix}model.2.{name}"
        ].clone()

    with torch.no_grad():
        model[2].weight.zero_()
        model[2].bias.zero_()

    wrapper.load_state_dict(legacy, strict=True)
    for key, value in expected.items():
        torch.testing.assert_close(wrapper.state_dict()[key], value)
    assert all(key in legacy for key in expected)

    wrapper.load_state_dict(expected, strict=True)

    conflicting = dict(legacy)
    conflicting[f"{prefix}last_layer.weight"] = legacy[f"{prefix}last_layer.weight"] + 1
    with pytest.raises(RuntimeError, match="last_layer.weight"):
        wrapper.load_state_dict(conflicting, strict=True)


def test_feature_extractor_model_kwargs():
    X = torch.randn(10, 3)
    fe = FeatureExtractor(ScaledModel())
    expected = fe.model(X, scale=2.0)

    # The last layer is unknown here, so this goes through `find_last_layer`
    out, _ = fe.forward_with_features(X, scale=2.0)
    assert torch.allclose(out, expected)

    # Now the last layer is known
    out, _ = fe.forward_with_features(X, scale=2.0)
    assert torch.allclose(out, expected)


@pytest.mark.parametrize("last_layer_name", ["2", None])
@pytest.mark.parametrize(
    "copy_fn",
    [copy.deepcopy, lambda fe: pickle.loads(pickle.dumps(fe))],
    ids=["deepcopy", "pickle"],
)
def test_copy_after_torch_func_has_its_own_cache(copy_fn, last_layer_name):
    # A forward pass inside a torch.func transform caches a functorch-wrapped tensor,
    # which can't be copied or pickled (#379).
    X, X_other = torch.randn(10, 3), torch.randn(4, 3)
    model = nn.Sequential(nn.Linear(3, 20), nn.Tanh(), nn.Linear(20, 2))
    fe = FeatureExtractor(model, last_layer_name)
    fe(X)
    torch.func.vmap(fe)(X)

    fe_copy = copy_fn(fe)
    out, features = fe.forward_with_features(X)

    # The copy's hook must fill the copy's cache and leave the original's alone
    out_copy, features_copy = fe_copy.forward_with_features(X_other)
    assert features_copy.shape == (4, 20)
    assert torch.equal(fe._features["2"], features)

    # Both give the same result on the same input
    out_copy, features_copy = fe_copy.forward_with_features(X)
    assert torch.equal(out_copy, out)
    assert torch.equal(features_copy, features)
