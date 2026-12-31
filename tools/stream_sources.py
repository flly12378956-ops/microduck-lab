"""Previously frozen R2 source sets. No per-file exceptions or partial matches.

In a26e05d and the first twelve-step relay comparison, Git's LF export and
the working tree differ only at tools/check_loaded_f00.py. Both WHOLE
source bundles are pinned separately for every supported experiment.
"""

_PRE_TRIM = {
    "8c792b380492519d87c386cd93433e609c9696405a7b51e89756438d49fbdb86": ("m25",),
    "51f50db401e64260cf9d276d2a8c274ae3fdaf7ee8d5e6ac31b3dab2481389c8": ("m25",),
    "dfab2f8e951e013471c23bf570e900a11260e377cf351f24d5879c0ba3a88019": (
        "base",
        "bridge",
        "pair",
        "open",
        "s40_open",
        "s42_open",
        "s43_open",
    ),
    "5a65e5233843d551613eb1c517762c7739a1ad9628247f5bb691cfe46198f581": (
        "base",
        "bridge",
        "pair",
        "open",
        "s40_open",
        "s42_open",
        "s43_open",
    ),
    "168b0f6b9bd7ed504d0af40d27c137c87b6de3df2063f64f732edc7e4cc5bd30": ("m17b_open",),
    "bd1125fc0e62019d5ad8c5e076ea29c49eda8e174e776367058abac166b5eb49": ("m17b_open",),
    "3382dfcde28fd2a2bf26a265bf847b230473840ebafb9fc671c3107c0332406a": ("m18_open",),
    "a184bfc5510f770601ad75ea365895ab4cdf5a9796fa4314d386a0a572c44e35": ("m18_open",),
    "817cb4dd03211dbaefe69b95433f820fad569fcfca9a3f97e6607129cb1b9494": (
        "assist",
        "s40",
        "s40d",
    ),
    "1587d56c23b03ce356cbebb36c25df0575d1ef4c34fb16d12e0d5be57dec72f7": (
        "assist",
        "s40",
        "s40d",
    ),
    "5ac3852bea4e8dd957e04565c1a2fd0cf2e7b14fc6bf9d77837d0859c7dc0888": (
        "s42",
        "s43",
    ),
    "9682783bb93af9068c9f36572ff64fb4ec7c59565b62a33db25f02dc6dd8cfde": (
        "s42",
        "s43",
    ),
    "c7a9b6a2de891ae1e77404a89d795668da6dcfce52263979abb5cb33df14d14c": ("m17b",),
    "b564a533531bc33366079f4377fb848cc4317edf721edae8596f3232d581929b": ("m17b",),
    "328abe5a2bb701f407b3ec193baf5500a82610fe8022f393210c76acca13397c": ("m18",),
    "f33401e7db839c81ba5a53930ab0288e174cef6e0ddc85428d6f6a2a198193c7": ("m18",),
    "f1796489d1ccee9e874c4e2b495aa3a2cbcc71ebadfd48696b7c18f6ef02a048": ("m19",),
    "f443bfb708b9d16f1500e5b8e51af620c3c052569509138ec011e327aac0656f": ("m19",),
    "28970de7415ad92fd01d80396036b43eef521df1571be0763720b2bece16090f": ("m20",),
    "bd54086a4aaf0013a76df32974382e7c511234a3293e4af2c9d5c4071e2d0e78": ("m20",),
    "7880478ac097dc5ecb89b7ec7cdada5f30e23311ab7a3ec9e5efb10f6d7d3ee4": ("m20f",),
    "075e1f24463b6b809f53c17b3feb0b48122251fdbf0b7babd6326be30c909b0b": ("m20f",),
    "4d0bff60b9f8ed7f878e87632fc4d75fb45d2357879dca5f19ac5c499c3fcb20": (
        "m21",
        "m22",
    ),
    "81294e6cbe00b0e4d8651f7ba071af7fb9f7c93e9230ba93267dfca8a33a2eec": (
        "m21",
        "m22",
    ),
    "1224e18e9ab08a1c9afaf749ad7a06c31bafe9cd233f8b9c7e5e82bb1c603bff": (
        "m21f",
        "m22f",
    ),
    "4b372ba8b983ffac7d7787c56b96ba86f167ef485dd3b1ecd2c42dc4b5c58180": (
        "m21f",
        "m22f",
    ),
    "c5763f832fcc49ec918e457e976342050c8d07a951fa315670a56d0c15534750": ("m23",),
    "788748edbc0f8ba88e131761bfbd7b78416cd4d45b206695bad2b1ca5040449c": ("m23",),
    "b562da1eae71a3d57efa679f6217b43aba2fac4f506bb56ea3c80129a2a49a0a": ("m24",),
    "68b81ab612d9726a9afbb4cc7f867b321c5de132cd42f0f720a923b7cfde4ea2": ("m24",),
}

_PRE_TRIM_RELAY = {
    "24179fafd53b918dee88544432d680138e59cc543e12c41a39d3eed7d593cd96": ("m25",),
    "a7900127bb7caa5d4ac60638073e6a40ed6ccbb8cad44f65613f9ed15fd91a98": ("m25",),
    "0f8a740ab83916ee54f2eafc8c6e12e4ff92d9df7fad2789bada62b84aa7ea83": ("m20",),
    "64d8d621a0d7e9290f72dc7ebf3d7844d598743d3c22c7cfcae41c52cb1ba1d0": ("m20",),
    "b77c80df8c1134c63bd8a33ac5c78d839f46f794e676407e82290026cd79b076": ("m20f",),
    "d11973d43e7a5e3296735c3d46721fb9593bf793732d17a269380d2f27f9eef2": ("m20f",),
    "8a54669eabb8052205137361762e6d84b96c06e4905466375eb1e637a6eb924b": (
        "m21",
        "m22",
    ),
    "ec336259a470aec3bcf23d558cf6d87c843c37149cf5ccc0914eaf23f046e7db": (
        "m21",
        "m22",
    ),
    "1449a74bda48caeb5f52dd14cea29143dc25b54b44458b6516dafc5160c9a7aa": (
        "m21f",
        "m22f",
    ),
    "da5235e33b6ec6bb0298e2d73929f6a853d55b15fae3cd340a836b12b2b43566": (
        "m21f",
        "m22f",
    ),
    "9570e4f73453926bd60955124037f2ae293f162ac820090cbad061a6c4612f69": ("m23",),
    "b5dca9e2d626694a57b5d4a683ea380af8dbdfac1e81f9802f47eaff2634167f": ("m23",),
    "13281dfcf34e269040ec60046cd77d115f4365cc10edd4e6cb58aecfbcb0a7e5": ("m24",),
    "ddf58d663847df330eb98cdd9a77c0027628182f6743cdd4ca33ecc00a7e8421": ("m24",),
}


def pre_trim(policy, stamp, *, relay):
    table = _PRE_TRIM_RELAY if relay else _PRE_TRIM
    return policy in table.get(stamp, ())
