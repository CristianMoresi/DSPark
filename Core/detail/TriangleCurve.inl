// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// Included by Oscillator.h inside dspark::detail.

/**
 * @brief Pitch-dependent factors of the leaky triangle.
 *
 * With increment d, the drive decays by 1 - d in a sample. Its decay
 * per unit of phase is L = -log(1 - d) / d and the steady peak of the
 * integrated square is tanh(L / 4). Corners need L and the kernel mix.
 * Every sample needs the reciprocal peak.
 */
struct TriangleCurve
{
    using Phase = double;
    // Each row covers 1/64 of a cycle per sample. Interpolate each
    // function at the seven Chebyshev roots in the row, in the local
    // coordinate x = 64 d - row - 1/2. Store the coefficients of
    // 1/tanh(L/4) first and then L, constant through degree six.
    static constexpr Phase data[32][14] = {
        { 0x1.0454a35b76babp+2, -0x1.f6b266fdf248cp-6, -0x1.3d0d36ab32b90p-14, -0x1.31c8df45f0603p-21,
          -0x1.78d5a1a9a1000p-28, -0x1.0605d1431b703p-34, -0x1.87ddf0998ce4dp-41,
          0x1.010157588de71p+0, 0x1.02b0b79259705p-7, 0x1.5b68be6855973p-14, 0x1.06816d9285eb8p-20,
          0x1.a7349d1b1eef3p-27, 0x1.63692c461de9dp-33, 0x1.32fe9c229f6a6p-39 },
        { 0x1.025cb17dbc766p+2, -0x1.f933c400e92d1p-6, -0x1.445be69aa3598p-14, -0x1.3de3615ca5961p-21,
          -0x1.8e0ad3c62c7a5p-28, -0x1.19354ee143321p-34, -0x1.ab4d0bfa40d56p-41,
          0x1.030c37085dc7fp+0, 0x1.0837623ef29c1p-7, 0x1.6807eecebfa02p-14, 0x1.142d3361deac3p-20,
          0x1.c4218d8320898p-27, 0x1.81a245d87534bp-33, 0x1.5255b20f9023bp-39 },
        { 0x1.006236dbc43b6p+2, -0x1.fbc4085c385b3p-6, -0x1.4bf53ed489dfep-14, -0x1.4aadb92a77b1cp-21,
          -0x1.a4d0e3f2a3c19p-28, -0x1.2e24b2c1f1781p-34, -0x1.d29755371f972p-41,
          0x1.05225768b1cbbp+0, 0x1.0df1d92972f47p-7, 0x1.7550bf9eb7886p-14, 0x1.22ca22e1ee631p-20,
          0x1.e3896759ec215p-27, 0x1.a2f7e7fb073bap-33, 0x1.75738c95f54fdp-39 },
        { 0x1.fcca48844eb71p+1, -0x1.fe63cd9913d1bp-6, -0x1.53dd850f51746p-14, -0x1.5834fe8ae6ea6p-21,
          -0x1.bd4cb0c0b94d2p-28, -0x1.450527a81e272p-34, -0x1.fe3b0395191d0p-41,
          0x1.074422c7eaf50p+0, 0x1.13e2da121e4c1p-7, 0x1.834ef9d8e2077p-14, 0x1.326d160042befp-20,
          0x1.02d70ad75a194p-26, 0x1.c7cae228f67d3p-33, 0x1.9cdf1e9b62452p-39 },
        { 0x1.f8cad3bf2aefdp+1, -0x1.0089db0e84988p-5, -0x1.5c19512514965p-14, -0x1.6687804dfd5e0p-21,
          -0x1.d7a72de1f8756p-28, -0x1.5e0e2fe2eaf76p-34, -0x1.176476cdcd7e2p-40,
          0x1.0972092064de8p+0, 0x1.1a0d53e2a04cfp-7, 0x1.920f6d8e292bap-14, 0x1.432d15a045260p-20,
          0x1.156ccc298e0e0p-26, 0x1.f089a5e558ff6p-33, 0x1.c934dd0067085p-39 },
        { 0x1.f4c5ee77470a1p+1, -0x1.01ea36eaea18ap-5, -0x1.64ad94c36dd8ap-14, -0x1.75b4e6f4c028bp-21,
          -0x1.f40dec2978226p-28, -0x1.797e9702d5791p-34, -0x1.3273d4cd929d4p-40,
          0x1.0bac807f08c47p+0, 0x1.20746b00cb592p-7, 0x1.a1a00da8d7506p-14, 0x1.55239ebbb55a8p-20,
          0x1.29af94e12bb7cp-26, 0x1.0ed93bfe08817p-32, 0x1.fb2a9d1f59643p-39 },
        { 0x1.f0bb7659ce054p+1, -0x1.0353557ab5f8cp-5, -0x1.6d9fa3f910860p-14, -0x1.85ce5bfd4655fp-21,
          -0x1.0959dafe056afp-27, -0x1.979d8c855eb46p-34, -0x1.50aba2c38a136p-40,
          0x1.0df40572f9a87p+0, 0x1.271b7e1743321p-7, 0x1.b2100f2d2e9f5p-14, 0x1.686cf16bd3f25p-20,
          0x1.3fce4a5ca9cbfp-26, 0x1.27eb03d449ab2p-32, 0x1.19ca1d46ec178p-38 },
        { 0x1.ecab479c98902p+1, -0x1.04c5976010b1ep-5, -0x1.76f53ebe8c2adp-14, -0x1.96e6b66f7bef8p-21,
          -0x1.19e8a1d6c49efp-27, -0x1.b8bbef4820490p-34, -0x1.727adb069df60p-40,
          0x1.10491b8753e9dp+0, 0x1.2e062b62eb991p-7, 0x1.c3700c71dbf2ap-14, 0x1.7d286b7aa5acap-20,
          0x1.57fde11e7f586p-26, 0x1.43cd4029f1cdap-32, 0x1.39b4984e9035ep-38 },
        { 0x1.e8953ce7299a1p+1, -0x1.06416337731e6p-5, -0x1.80b49b9c1d26ap-14, -0x1.a912ad7a2771fp-21,
          -0x1.2bd305fb12948p-27, -0x1.dd35d33e5f7f7p-34, -0x1.9862122555955p-40,
          0x1.12ac4dc81a789p+0, 0x1.353856961dd3ep-7, 0x1.d5d22ce5db87ap-14, 0x1.9378f0688d724p-20,
          0x1.727a454b27ee7p-26, 0x1.62df97a289c76p-32, 0x1.5de5af8451916p-38 },
        { 0x1.e4792f39d03a6p+1, -0x1.07c726140e5c9p-5, -0x1.8ae47393b42dep-14, -0x1.bc6912144968ap-21,
          -0x1.3f3c9abe07b4fp-27, -0x1.02ba2679661bbp-33, -0x1.c2f6a56e3e50cp-40,
          0x1.151e2f5390487p+0, 0x1.3cb62f652f425p-7, 0x1.e94a521293a5fp-14, 0x1.ab85612f361b6p-20,
          0x1.8f876aff51417p-26, 0x1.85906e3934f4ap-32, 0x1.87079f95374dbp-38 },
        { 0x1.e056f5d2bf358p+1, -0x1.09575408d272cp-5, -0x1.958c0f7c966cbp-14, -0x1.d10310c2ab40dp-21,
          -0x1.544d57b67b9d9p-27, -0x1.18f7c8762c183p-33, -0x1.f2e68f7024c9ep-40,
          0x1.179f5bf9669b4p+0, 0x1.448438d2c870dp-7, 0x1.fdee4aa6e11ccp-14, 0x1.c579267b0e60cp-20,
          0x1.af728e3638af9p-26, 0x1.ac5f7e76f82ddp-32, 0x1.b5e2f0647a580p-38 },
        { 0x1.dc2e6610e4a06p+1, -0x1.0af268bf9f016p-5, -0x1.a0b357054fd4bp-14, -0x1.e6fc7cd60544fp-21,
          -0x1.6b323c2d949d6p-27, -0x1.3198bc1d3e634p-33, -0x1.147e841d8f88fp-39,
          0x1.1a3078e9591bdp+0, 0x1.4ca7515604702p-7, 0x1.09eb063dcc2bbp-13, 0x1.e184d09d054e4p-20,
          0x1.d293aba4f917cp-26, 0x1.d7e0f74bc83a1p-32, 0x1.eb648e23ff64dp-38 },
        { 0x1.d7ff535445856p+1, -0x1.0c98e8206240fp-5, -0x1.ac62e19963c58p-14, -0x1.fe7426b58a8b3p-21,
          -0x1.841e0e08bb23cp-27, -0x1.4cec3fb30fe6cp-33, -0x1.3314105b13e5bp-39,
          0x1.1cd2357308aacp+0, 0x1.5524bbf8655e2p-7, 0x1.158dfb566b54ep-13, 0x1.ffded11c87f58p-20,
          0x1.f94f3e03a5e29p-26, 0x1.04609e16836c7p-31, 0x1.1452a14f7e1e0p-37 },
        { 0x1.d3c98edb99dcdp+1, -0x1.0e4b5f0a2cfa8p-5, -0x1.b8a409727de59p-14, -0x1.0bc61f8b313f3p-20,
          -0x1.9f4a3974c4d9dp-27, -0x1.6b4dad005546ap-33, -0x1.55bfca47f28cfp-39,
          0x1.1f854bd926857p+0, 0x1.5e022a8e7c44ep-7, 0x1.21ee8e8b7d924p-13, 0x1.1062294ea190dp-19,
          0x1.120c26ea0beb8p-25, 0x1.1fe4b63c9c8f3p-31, 0x1.3779738c11ff7p-37 },
        { 0x1.cf8ce79edc778p+1, -0x1.100a64208fe73p-5, -0x1.c5810129368e6p-14, -0x1.193564aee1ce9p-20,
          -0x1.bcf7d7bc777d9p-27, -0x1.8d269da9ee38ap-33, -0x1.7d268efdef899p-39,
          0x1.224a823a4cb75p+0, 0x1.6745c933d60dap-7, 0x1.2f1ccf62181cep-13, 0x1.223d1a630e435p-19,
          0x1.29b97279ecf19p-25, 0x1.3ef27041c454cp-31, 0x1.5feddfcff9605p-37 },
        { 0x1.cb492a267877fp+1, -0x1.11d698aff2191p-5, -0x1.d304ec2839c59p-14, -0x1.279d0fee7a01fp-20,
          -0x1.dd70e51fa03acp-27, -0x1.b2f17e55047ddp-33, -0x1.aa0b55526bdbfp-39,
          0x1.2522ab92387d3p+0, 0x1.70f64b39844f7p-7, 0x1.3d2a849144641p-13, 0x1.35a719857fffbp-19,
          0x1.43fb7dac73eafp-25, 0x1.6213eb57238d2p-31, 0x1.8e9e48622bb64p-37 },
        { 0x1.c6fe205eb266ap+1, -0x1.13b0a9abfb727p-5, -0x1.e13bfa764e0f5p-14, -0x1.3714c690b4a07p-20,
          -0x1.0084d7a27ba78p-26, -0x1.dd3ca9e2c62adp-33, -0x1.dd5575ba449d8p-39,
          0x1.280ea8d681c04p+0, 0x1.7b1af9bea939fp-7, 0x1.4c2b651af29b3p-13, 0x1.4acc1f5c4bc45p-19,
          0x1.6129fbbe2160ep-25, 0x1.89ebcd3902570p-31, 0x1.c4a91537c5a95p-37 },
        { 0x1.c2ab9166dd8b6p+1, -0x1.159950cbacfdbp-5, -0x1.f03388610423ap-14, -0x1.47b6ff1efa656p-20,
          -0x1.1411440c4c4e7p-26, -0x1.065716436afd8p-32, -0x1.0c0c36bf64fdep-38,
          0x1.2b0f6a3262fa4p+0, 0x1.85bbc434119cbp-7, 0x1.5c355a33ffc7fp-13, 0x1.61de0b3d9e79cp-19,
          0x1.81aa71bc71c60p-25, 0x1.b73a41966bd7ap-31, 0x1.01b3d687c9860p-36 },
        { 0x1.be51415bdeaaap+1, -0x1.179155c757370p-5, -0x1.fffa42ab978bdp-14, -0x1.59a169623e728p-20,
          -0x1.2994e5d99d027p-26, -0x1.21042b6502f0dp-32, -0x1.2dcec0c74e092p-38,
          0x1.2e25f065b21e4p+0, 0x1.90e153177860ep-7, 0x1.6d60cb9084979p-13, 0x1.7b1593f545179p-19,
          0x1.a5f2c018d823bp-25, 0x1.eae32148996eap-31, 0x1.263e1ffe510a0p-36 },
        { 0x1.b9eef11d6b2aap+1, -0x1.19998fbd50ff6p-5, -0x1.0850280263cbcp-13, -0x1.6cf568165124bp-20,
          -0x1.414f25b6dab87p-26, -0x1.3f17a9a211c51p-32, -0x1.54b7e15bb8882p-38,
          0x1.31534e4bd1d49p+0, 0x1.9c951d40fb3abp-7, 0x1.7fc8f7fd3992dp-13, 0x1.96b36544c4943p-19,
          0x1.ce8c3538214cfp-25, 0x1.12fac71fd287bp-30, 0x1.50f199077bd2ep-36 },
        { 0x1.b5845e0d5e7aep+1, -0x1.1bb2e6c3271eap-5, -0x1.111bc056423f7p-13, -0x1.81d89fd42d91ep-20,
          -0x1.5b891a605221fp-26, -0x1.6117ffe153971p-32, -0x1.81b58e195be5ep-38,
          0x1.3498aa9027b48p+0, 0x1.a8e1802e1cc9ep-7, 0x1.938c5c95e78d6p-13, 0x1.b50173a9aac41p-19,
          0x1.fc1749cc9e72fp-25, 0x1.34dab3ac37b08p-30, 0x1.83049b372f91cp-36 },
        { 0x1.b11141c866cb6p+1, -0x1.1dde55a9fb99ep-5, -0x1.1a69c2b0735dcp-13, -0x1.98759f7ebd015p-20,
          -0x1.789748253f45fp-26, -0x1.87a42e5e48799p-32, -0x1.b5e7a4cbc8df1p-38,
          0x1.37f741968ea07p+0, 0x1.b5d1dbca1d2c7p-7, 0x1.a8cd2d68c0349p-13, 0x1.d654924691603p-19,
          0x1.17a8185063cdep-24, 0x1.5bd38a6591fdcp-30, 0x1.bdf3c1ef375bep-36 },
        { 0x1.ac9551d72cee3p+1, -0x1.201cebfdff3e4p-5, -0x1.2445177197de7p-13, -0x1.b0fca77c90de6p-20,
          -0x1.98dbbe5935378p-26, -0x1.b378fee696b1fp-32, -0x1.f2abeba1c2dddp-38,
          0x1.3b70679f540b3p+0, 0x1.c372b24c56891p-7, 0x1.bfb1e2f5c652cp-13, 0x1.fb0e59bd99558p-19,
          0x1.348a377c5118cp-24, 0x1.88cf2a8b2c254p-30, 0x1.01ca010700d18p-35 },
        { 0x1.a8103f56f8c99p+1, -0x1.226fd04a629cdp-5, -0x1.2eb9dbd628d11p-13, -0x1.cba4964b25b53p-20,
          -0x1.bcc8a94f6bef4p-26, -0x1.e57782b814a4cp-32, -0x1.1cd6abb667114p-37,
          0x1.3f058b2f9db85p+0, 0x1.d1d1cce3c3b39p-7, 0x1.d865e0c0ce54cp-13, 0x1.11cfb94840feap-18,
          0x1.5534e0dee2748p-24, 0x1.bce873614e9bfp-30, 0x1.2b150118f8fa0p-35 },
        { 0x1.a381b698aae21p+1, -0x1.24d842acdd7f4p-5, -0x1.39d58ce022bacp-13, -0x1.e8ac029130b14p-20,
          -0x1.e4e375a7e53b1p-26, -0x1.0f56980697d06p-31, -0x1.467bcc8590c17p-37,
          0x1.42b837c8a7feep+0, 0x1.e0fe660c4fdb2p-7, 0x1.f31a3a2773654p-13, 0x1.28452d3a7b50dp-18,
          0x1.7a4353bdfd54ep-24, 0x1.f97719052cf20p-30, 0x1.5c44342d5d0f3p-35 },
        { 0x1.9ee95eb4b2e79p+1, -0x1.27579fc60fd98p-5, -0x1.45a7397e7ab0ap-13, -0x1.042d466fceb6ap-19,
          -0x1.08e454e41817bp-25, -0x1.302f0ab5b2658p-31, -0x1.7788259c1389ep-37,
          0x1.468a18fa327c0p+0, 0x1.f1095a98dbdb3p-7, 0x1.08034df4ce30ap-12, 0x1.4133612a1d550p-18,
          0x1.a46e80bc87035p-24, 0x1.200f5d561411fp-29, 0x1.971bb7c14674fp-35 },
        { 0x1.9a46d9127111cp+1, -0x1.29ef64169e07dp-5, -0x1.523fbd65651c7p-13, -0x1.15813af7c0658p-19,
          -0x1.2218527bb869ap-25, -0x1.5608df4612df3p-31, -0x1.b18bc9d2a4b35p-37,
          0x1.4a7cfddebe639p+0, 0x1.0102b15b33a2bp-6, 0x1.17b53133573bep-12, 0x1.5cf2d56e64471p-18,
          0x1.d493b09f25b63p-24, 0x1.49711ea7cce6bp-29, 0x1.ddd47a593f2b6p-35 },
        { 0x1.9599c0e12a5a3p+1, -0x1.2ca12fdc2366ap-5, -0x1.5fb2066103133p-13, -0x1.288144c6f6007p-19,
          -0x1.3e7ac0d2a4b96p-25, -0x1.81d1ccffcf4bbp-31, -0x1.f67959c2f3396p-37,
          0x1.4e92dd130f96cp+0, 0x1.0a03aa3a4bbd9p-6, 0x1.28c6f34ae738ap-12, 0x1.7beb3823efc92p-18,
          0x1.05de71c080b18p-23, 0x1.7a1e640312dc6p-29, 0x1.199f58b938131p-34 },
        { 0x1.90e1aa8063853p+1, -0x1.2f6ecb8512d79p-5, -0x1.6e136659d09f9p-13, -0x1.3d643966e7297p-19,
          -0x1.5e8d3592d1649p-25, -0x1.b4abfa690252fp-31, -0x1.2460fc523ba64p-36,
          0x1.52cdd93dd0ca5p+0, 0x1.139338dcfdc0bp-6, 0x1.3b62072c1840cp-12, 0x1.9e96820feeef1p-18,
          0x1.2595b547e7ba6p-23, 0x1.b3a11e4bec4dcp-29, 0x1.4d77e83f6ba7fp-34 },
        { 0x1.8c1e22d510ff6p+1, -0x1.325a2cd791d14p-5, -0x1.7d7bf4ce42eebp-13, -0x1.5469c9ee2d54fp-19,
          -0x1.82ea6830e6436p-25, -0x1.effb812246062p-31, -0x1.55bd256367402p-36,
          0x1.5730464075220p+0, 0x1.1dbe61fe20c77p-6, 0x1.4fb61810d4e2ap-12, 0x1.c584d3554c498p-18,
          0x1.4a32b4f1fde7ep-23, 0x1.f7e4db25cfbcfp-29, 0x1.8cc028c39d7b1p-34 },
        { 0x1.874eae888d75cp+1, -0x1.35657ced8dc5ep-5, -0x1.8e070338f12a0p-13, -0x1.6ddc41b7d795cp-19,
          -0x1.ac4bff9382d2ap-25, -0x1.1abbfb14e225cp-30, -0x1.9145e57dba8b9p-36,
          0x1.5bbcaf2facdc5p+0, 0x1.2893c4529ce0ep-6, 0x1.65fa2f2ba849ep-12, 0x1.f161456ba58f9p-18,
          0x1.74a395eef2e64p-23, 0x1.24a964326fddfp-28, 0x1.da6fb768e14dcp-34 },
        { 0x1.8272c92db10e4p+1, -0x1.38931f3018fadp-5, -0x1.9fd3a8c351091p-13, -0x1.8a12adf1cc639p-19,
          -0x1.db91f130f2178p-25, -0x1.43a1a9b4968b0p-30, -0x1.d97b8f7fc084bp-36,
          0x1.6075dd3845b4dp+0, 0x1.3423d8e341077p-6, 0x1.7e6e1a4448c38p-12, 0x1.117bfc68f6701p-17,
          0x1.a60cc13baf89fp-23, 0x1.557b769bf29c8p-28, 0x1.1d3164cc9f8afp-33 },
    };

    // Keep every product rounded identically in a block and on its own.
    static DSPARK_OSC_INLINE Phase curveSum(Phase base, Phase arg, Phase coeff) noexcept
    {
        Phase p = arg * coeff;
        DSPARK_OSC_ROUNDED(p);
        return base + p;
    }

    template <bool Decay>
    [[nodiscard]] static DSPARK_OSC_INLINE Phase triangleCurveAt(Phase inc) noexcept
    {
        const Phase slot = inc * 64.0;
        const int index = std::min(static_cast<int>(slot), 31);
        const Phase x = slot - (static_cast<Phase>(index) + 0.5);
        const Phase* c = data[index] + (Decay ? 7 : 0);
        Phase val = c[6];
        val = curveSum(c[5], x, val);
        val = curveSum(c[4], x, val);
        val = curveSum(c[3], x, val);
        val = curveSum(c[2], x, val);
        val = curveSum(c[1], x, val);
        val = curveSum(c[0], x, val);
        return val;
    }

    /**
     * @brief Mix the parabolic and triangular kernels to cancel the
     *        first odd harmonic in the band that folds below 20 kHz.
     *
     * For f cycles per sample and x = 2 pi f the required weight is
     * 3 (sin x - x cos x) / (3 sin x - x (2 + cos x)). Where the
     * parabolic response stays positive the weight is zero. Its
     * first negative lobe lies inside 0.7 < f < 1.25. Two odd
     * harmonics are 2 d apart, so the first harmonic in the band
     * is below low + 2 d. A rational interpolant of degree eight
     * in numerator and denominator at the 17 Chebyshev roots on
     * [0.7, 1.3] gives the weight in that lobe.
     */
    [[nodiscard]] static Phase triangleBlendAt(Phase inc, double sampleRate) noexcept
    {
        if (!(inc > 0.0 && inc < 0.5)) return 0.0;
        const Phase low = std::max(0.5, 1.0 - 20000.0 / sampleRate);
        if (low + 2.0 * inc < 0.6875) return 0.0;
        const auto first = static_cast<std::int64_t>(std::ceil(low / inc));
        const Phase f = static_cast<Phase>(first | 1) * inc;
        if (!(f > 0.7 && f <= 2.0 - low && f < 1.25)) return 0.0;
        const Phase x = f - 1.0;
        const Phase p1_0 = curveSum(0x1.0000000000000p+0, x, -0x1.176667022e921p+1);
        const Phase p1_1 = curveSum(-0x1.e05765b4632f8p+3, x, 0x1.61266ee059ef0p+4);
        const Phase p1_2 = curveSum(0x1.92eda047aa279p+3, x, -0x1.d0aecbcb01510p+3);
        const Phase p1_3 = curveSum(-0x1.9f4a262c6c2fap+2, x, 0x1.42fdc4393016fp+1);
        const Phase q1_0 = curveSum(0x1.0000000000000p+0, x, -0x1.176667022e91ep+1);
        const Phase q1_1 = curveSum(-0x1.d9e7fc7995917p+0, x, 0x1.a06daaaa063f0p+2);
        const Phase q1_2 = curveSum(0x1.6645f8e978d2ep+1, x, -0x1.1dc064eeeecd9p+2);
        const Phase q1_3 = curveSum(-0x1.b41e32c5dc75cp+0, x, 0x1.a55ffd717ac6fp-1);
        const Phase z2 = x * x;
        const Phase p2_0 = curveSum(p1_0, z2, p1_1);
        const Phase p2_1 = curveSum(p1_2, z2, p1_3);
        const Phase q2_0 = curveSum(q1_0, z2, q1_1);
        const Phase q2_1 = curveSum(q1_2, z2, q1_3);
        const Phase z4 = z2 * z2;
        const Phase p4_0 = curveSum(p2_0, z4, p2_1);
        const Phase q4_0 = curveSum(q2_0, z4, q2_1);
        const Phase z8 = z4 * z4;
        const Phase p8_0 = curveSum(p4_0, z8, 0x1.6185cc037e163p+0);
        const Phase q8_0 = curveSum(q4_0, z8, 0x1.c0584d8491b53p-2);
        return std::clamp(p8_0 / q8_0, 0.0, 1.0);
    }
};
