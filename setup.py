"""Map the pinned codec into wheels without installing top-level gpu or foveakv packages."""
from setuptools import find_packages, setup

codec = "hgrt._foveakv_v2"
setup(
    packages=find_packages("src") + [codec, codec + ".gpu", codec + ".foveakv"],
    package_dir={"": "src", codec: "third_party/foveakv_v2"},
)
