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
    // Each interval is 1/64 wide. Expand at high precision in the
    // original argument before rounding the coefficients to double.
    static constexpr int pitchScale = 64;
    static constexpr int weightScale = 64;
#if DSPARK_SERIES == 3
    static constexpr int pitchDegree = 3;
    static constexpr int weightDegree = 3;
    static constexpr Phase pitch[32][8] = {
        { 0x1.054fad97c8443p+2, -0x1.f57722feaf003p+0, -0x1.39794ec18d6e4p-2, -0x1.31caeb5192e63p-3,
          0x1.ffffffff2dc45p-1, 0x1.000006912e2f2p-1, 0x1.5544f39f978c7p-2, 0x1.06843464de775p-2 },
        { 0x1.054fadb3513a8p+2, -0x1.f5776f3e17dfbp+0, -0x1.3930627661884p-2, -0x1.3de593c743585p-3,
          0x1.fffffe0c6d2b6p-1, 0x1.00015f9f16432p-1, 0x1.54a0134367833p-2, 0x1.143036a66a5cap-2 },
        { 0x1.054fae87a7510p+2, -0x1.f578a6b4ebf7bp+0, -0x1.38969266d4651p-2, -0x1.4ab01573dd356p-3,
          0x1.ffffeeddfb723p-1, 0x1.0006f040b701cp-1, 0x1.5340747328161p-2, 0x1.22cd68d1be589p-2 },
        { 0x1.054fb16f796b6p+2, -0x1.f57b86ba058e5p+0, -0x1.37a2b42b41a96p-2, -0x1.58378895363a5p-3,
          0x1.ffffb9162d0f9p-1, 0x1.00143d25dfe98p-1, 0x1.510c8a15ba556p-2, 0x1.3270a59607103p-2 },
        { 0x1.054fb8ad1526ep+2, -0x1.f580ec4939335p+0, -0x1.364a9470dc84fp-2, -0x1.668a3c6a5d238p-3,
          0x1.ffff3181b3aadp-1, 0x1.002d7f1a87942p-1, 0x1.4de76f43f9b07p-2, 0x1.4330f6b390effp-2 },
        { 0x1.054fc79c977ebp+2, -0x1.f589d8cd7d134p+0, -0x1.3482d5bd5ae35p-2, -0x1.75b7d9f1ee2e0p-3,
          0x1.fffe1684b7e5ep-1, 0x1.0057c282464e6p-1, 0x1.49b06e389e5f6p-2, 0x1.5527da20a551cp-2 },
        { 0x1.054fe2ef9eb75p+2, -0x1.f59777ad93651p+0, -0x1.323eca7bca52ep-2, -0x1.85d18b385f603p-3,
          0x1.fffc0a89036a0p-1, 0x1.00990c72da479p-1, 0x1.4442744079e05p-2, 0x1.68719117e3427p-2 },
        { 0x1.055010f451127p+2, -0x1.f5ab24bccca62p+0, -0x1.2f704991359dbp-2, -0x1.96ea27e75a7f3p-3,
          0x1.fff88d363bc3dp-1, 0x1.00f8868046197p-1, 0x1.3d736f58c7d28p-2, 0x1.7d2d7aafa6533p-2 },
        { 0x1.055059e9eb314p+2, -0x1.f5c673b7d6948p+0, -0x1.2c077c94f66d4p-2, -0x1.a91667e5cdee0p-3,
          0x1.fff2f330cca1bp-1, 0x1.017eb285f2872p-1, 0x1.35139184113c7p-2, 0x1.937e7be6ebfafp-2 },
        { 0x1.0550c8657d6cbp+2, -0x1.f5eb38fd4278ap+0, -0x1.27f2a69ec56c9p-2, -0x1.bc6d1cfce34d8p-3,
          0x1.ffea5c0cc57adp-1, 0x1.0235a7fde9296p-1, 0x1.2aec7515579f0p-2, 0x1.ab8b7770eefe7p-2 },
        { 0x1.055169ca0ddc3p+2, -0x1.f61b93bac6c6ep+0, -0x1.231de26a46872p-2, -0x1.d10774a1cd18ap-3,
          0x1.ffdda60ed75f3p-1, 0x1.03295ccce8044p-1, 0x1.1ec01c3c7a501p-2, 0x1.c57fd7f9083a9p-2 },
        { 0x1.05524ed8038aap+2, -0x1.f659f9d39fca5p+0, -0x1.1d72d652fd6a2p-2, -0x1.e7014338f5b8ep-3,
          0x1.ffcb5f3dd0f7cp-1, 0x1.0467fbd3b75f5p-1, 0x1.1047c4f36c529p-2, 0x1.e18c3020e27afp-2 },
        { 0x1.05538c589684ap+2, -0x1.f6a945d2545ffp+0, -0x1.16d85c61db269p-2, -0x1.fe795a6689564p-3,
          0x1.ffb1b3292ee16p-1, 0x1.06024c18ed65bp-1, 0x1.fe6511f8d61b7p-3, 0x1.ffe6f42178a6bp-2 },
        { 0x1.05553beb0a1a6p+2, -0x1.f70cc74922b49p+0, -0x1.0f321c4be4ef0p-2, -0x1.0bc8f6268b3f2p-2,
          0x1.ff8e54a3f73a5p-1, 0x1.080c2c00ab371p-1, 0x1.d6477fb9c95d1p-3, 0x1.1066a8e17a818p-1 },
        { 0x1.05577cfabfdb5p+2, -0x1.f78856193aeb4p+0, -0x1.066014d3f647ap-2, -0x1.19387efc1d219p-2,
          0x1.ff5e6284089ddp-1, 0x1.0a9d24d23bac6p-1, 0x1.a7622d22b0878p-3, 0x1.2242162ccf485p-1 },
        { 0x1.055a75e6cb0b4p+2, -0x1.f8206932adc0dp+0, -0x1.f87c22f6f4361p-3, -0x1.27a075d176aafp-2,
          0x1.ff1e463a8f00bp-1, 0x1.0dd11bc89f5ddp-1, 0x1.70c09c0093222p-3, 0x1.35aca1d52d59dp-1 },
        { 0x1.055e5565aae30p+2, -0x1.f8da317ed4a6dp+0, -0x1.e1461191eee0ep-3, -0x1.3718810a0864dp-2,
          0x1.fec98acee82c3p-1, 0x1.11c92728f497dp-1, 0x1.31491ba2f5420p-3, 0x1.4ad2470b80a56p-1 },
        { 0x1.05635432515bdp+2, -0x1.f9bbb9ce935fap+0, -0x1.c6c0bd3f2516bp-3, -0x1.47bb187b5371ap-2,
          0x1.fe5aaa6540627p-1, 0x1.16ac8f6a7b67ep-1, 0x1.cf6cd452197e5p-4, 0x1.61e4e826a4cfcp-1 },
        { 0x1.0569b712c02e9p+2, -0x1.facc0cd73c22fp+0, -0x1.a8820a4c0f264p-3, -0x1.59a5ed72ec04dp-2,
          0x1.fdcacfff77b8cp-1, 0x1.1caa06777b874p-1, 0x1.2520334933443p-4, 0x1.7b1d3f81ca358p-1 },
        { 0x1.0571d14c7c976p+2, -0x1.fc136286c7399p+0, -0x1.8610eb022c3a9p-3, -0x1.6cfa6474f7aaep-2,
          0x1.fd118a89592fdp-1, 0x1.23f92193c9bbdp-1, 0x1.810b9f07a3158p-6, 0x1.96bbfd1afd8d6p-1 },
        { 0x1.057c07a021264p+2, -0x1.fd9b5645f6921p+0, -0x1.5ee2f037c5342p-3, -0x1.81de24342d14bp-2,
          0x1.fc246d76105c8p-1, 0x1.2cdc25ae5b2fdp-1, -0x1.0645e58ec1227p-5, 0x1.b50b1a7f481f3p-1 },
        { 0x1.0588d3ebbb99bp+2, -0x1.ff6f28217b704p+0, -0x1.32596494c9299p-3, -0x1.987bbe0f76776p-2,
          0x1.faf69a2db1f4ap-1, 0x1.37a23a0615c6dp-1, -0x1.89b2275307967p-4, 0x1.d65f70e2e4849p-1 },
        { 0x1.0598c99bd582ap+2, -0x1.00ce05a8293b8p+1, -0x1.ff7bb28669891p-4, -0x1.b10375608c750p-2,
          0x1.f9782c33369a5p-1, 0x1.44aa1a6023326p-1, -0x1.5c6a35e821160p-3, 0x1.fb1aa036eda4ap-1 },
        { 0x1.05ac9b1d8e8efp+2, -0x1.0218c296a497bp+1, -0x1.8c7c0922fb5d8p-4, -0x1.cbac2c293090fp-2,
          0x1.f795802b3e1dfp-1, 0x1.546568f9fb574p-1, -0x1.05b8d494cc22dp-2, 0x1.11d6acea0e7d8p+0 },
        { 0x1.05c52091cc0a4p+2, -0x1.03a0f04354b87p+1, -0x1.09cd964dfbe61p-4, -0x1.e8b47d45f0e06p-2,
          0x1.f5364b9ea1ae2p-1, 0x1.675cc96865443p-1, -0x1.6ad5f69491aa8p-2, 0x1.284d1316df5d9p+0 },
        { 0x1.05e360133199cp+2, -0x1.05715d17d3a86p+1, -0x1.d4f21238ed367p-6, -0x1.0432072bf989ep-1,
          0x1.f23c784858ecap-1, 0x1.7e34f96c50b02p-1, -0x1.dfc1336fad9a8p-2, 0x1.413c61a507fb9p+0 },
        { 0x1.060897f7b5997p+2, -0x1.0796d68b59db9p+1, 0x1.9e39375c6be60p-7, -0x1.1586931b3d797p-1,
          0x1.ee82b1b0fe6dep-1, 0x1.99b52c6783b9dp-1, -0x1.338bd679c86cep-1, 0x1.5cfd20f75978bp+0 },
        { 0x1.06364b9508fa4p+2, -0x1.0a2092f23fe0cp+1, 0x1.e8767a2c11f94p-5, -0x1.28874c0e29fa2p-1,
          0x1.e9da8e6d7fc9ep-1, 0x1.bacf02dd6f10fp-1, -0x1.81fa9e7754ac8p-1, 0x1.7bf709170fd16p+0 },
        { 0x1.066e5337423a0p+2, -0x1.0d20b43a9f39ep+1, 0x1.cfa10bbecb3b8p-4, -0x1.3d6b0c16d0c68p-1,
          0x1.e40a3706d5ed2p-1, 0x1.e2a8932e8ecc8p-1, -0x1.dd081ad11069ep-1, 0x1.9ea41f18e1397p+0 },
        { 0x1.06b2f02ecc5dfp+2, -0x1.10acea4514760p+1, 0x1.650c0014e2308p-3, -0x1.547189dc31d52p-1,
          0x1.dcc962a48793ep-1, 0x1.09548f0efd5fdp+0, -0x1.23770892653f3p+0, 0x1.c594927c255ccp+0 },
        { 0x1.0706e62274d29p+2, -0x1.14df3d90c02c7p+1, 0x1.f43f4c982b429p-3, -0x1.6de51797b0316p-1,
          0x1.d3bd74032789ep-1, 0x1.26449e33a5d01p+0, -0x1.612d63329a656p+0, 0x1.f1739001e8930p+0 },
        { 0x1.076d9b338b156p+2, -0x1.19d70dac139a4p+1, 0x1.4c26d8fb9a25dp-2, -0x1.8a1ccaff19f98p-1,
          0x1.c8746e8fc5962p-1, 0x1.4933cc01a8985p+0, -0x1.a9465dc3b17fcp+0, 0x1.1186a844ab385p+1 },
    };
    static constexpr Phase weight[36][4] = {
        { -0x1.bdf0859a0fc44p+4, 0x1.612b71c20148ep+6, -0x1.7803feccb7547p+6, 0x1.181aaf6a85431p+5 },
        { -0x1.a6bc967261cb9p+4, 0x1.486a835fc5c6ap+6, -0x1.54cddc748823bp+6, 0x1.ed6c7f1b8a9fbp+4 },
        { -0x1.90ad00900971bp+4, 0x1.3164864e3726ap+6, -0x1.34c42d46813eap+6, 0x1.b1faf81ad1410p+4 },
        { -0x1.7b9792ccf7ae7p+4, 0x1.1bdb87911fb46p+6, -0x1.176ffcccdfbebp+6, 0x1.7cb8c427f0abfp+4 },
        { -0x1.6752c21a90f01p+4, 0x1.07961a04d8e0ap+6, -0x1.f8cf9dbfb5278p+5, 0x1.4ca853d42b1c6p+4 },
        { -0x1.53b4d588f0d85p+4, 0x1.e8bc504d91d5cp+5, -0x1.c699f67b5eaa6p+5, 0x1.20ee7bf7930b5p+4 },
        { -0x1.409308b1daed7p+4, 0x1.c3ffb5c0ed58cp+5, -0x1.9792cf69f3f8dp+5, 0x1.f197a7ba48220p+3 },
        { -0x1.2dc09ece32133p+4, 0x1.a0911af1d8c2bp+5, -0x1.6b1b17c3f4dc0p+5, 0x1.a72e6a2f41253p+3 },
        { -0x1.1b0de0bd80644p+4, 0x1.7e0b8fbf7343cp+5, -0x1.409d5b434a59fp+5, 0x1.61723fc1eb098p+3 },
        { -0x1.0847005fc6322p+4, 0x1.5c087302539d7p+5, -0x1.178a9190d023dp+5, 0x1.1f4fa8f4d1a51p+3 },
        { -0x1.ea65b7f4ac462p+3, 0x1.3a1d5fc5c5918p+5, -0x1.deae5eab1e52ap+4, 0x1.bf8ff3b0b4f9fp+2 },
        { -0x1.c3233a6b329a3p+3, 0x1.17da0b39a937cp+5, -0x1.8ef0d39afccfbp+4, 0x1.43d72e902df88p+2 },
        { -0x1.9a3661df7e3bbp+3, 0x1.e98c208185694p+4, -0x1.3ec347c46ffe6p+4, 0x1.9353dca247388p+1 },
        { -0x1.6efb306909260p+3, 0x1.a0bd561f7b15bp+4, -0x1.da080cb456d08p+3, 0x1.3d22654e7d901p+0 },
        { -0x1.40b62ff39d5dcp+3, 0x1.5428df9cf9c4ep+4, -0x1.3108d33ebfe9ep+3, -0x1.6842596d4800bp-1 },
        { -0x1.0e90ac19dd02ep+3, 0x1.0292285f4295ap+4, -0x1.0013b9df1cbc6p+2, -0x1.5a0c1fbc40191p+1 },
        { -0x1.af29ff135b9ebp+2, 0x1.5535df2d4d08ap+3, 0x1.dcdde8fae41c7p+0, -0x1.32741bd75af50p+2 },
        { -0x1.3556b566b559fp+2, 0x1.2b01a8b95b582p+2, 0x1.04ba2a807ac1dp+3, -0x1.bf1de930cc37ap+2 },
        { -0x1.5a5eba3b00e0fp+1, -0x1.ea59c26c9f186p+0, 0x1.de4de689dcc10p+3, -0x1.2a6ae962a7af3p+3 },
        { -0x1.3f39f3fcf5b68p-2, -0x1.26c459a087169p+3, 0x1.65bae720573f6p+4, -0x1.7ab7a4f5c113fp+3 },
        { 0x1.32b9ef69f6941p+1, -0x1.155ae5cff8652p+4, 0x1.e7b03e9241b6ap+4, -0x1.d1592d53e48cdp+3 },
        { 0x1.5dedc6cf456c4p+2, -0x1.a67eb4158b0d8p+4, 0x1.3b4a55e9a2766p+5, -0x1.17915c04e5084p+4 },
        { 0x1.1e756f5e61a92p+3, -0x1.24534915a5a27p+5, 0x1.89e748030f3ddp+5, -0x1.4a623e640a8ebp+4 },
        { 0x1.9c9aef11fb8f0p+3, -0x1.7eb08508ea561p+5, 0x1.e0369ae77fbc3p+5, -0x1.8157b1dff2212p+4 },
        { 0x1.153a1bc7a6beep+4, -0x1.e2cf042b12693p+5, 0x1.1f37b00a2c9a1p+6, -0x1.bc75254e9d9ebp+4 },
        { 0x1.6422cbe56587dp+4, -0x1.284b0e46424b8p+6, 0x1.522018ac3a258p+6, -0x1.fb69890c3297cp+4 },
        { 0x1.ba775711dd202p+4, -0x1.637cde37a6bb0p+6, 0x1.883e5abf0f1e1p+6, -0x1.1eb0f093bc83fp+5 },
        { 0x1.0b3f84a9a7006p+5, -0x1.a1b4345e7e290p+6, 0x1.c05332828da6bp+6, -0x1.40647b38b6358p+5 },
        { 0x1.3a550ff2acddep+5, -0x1.e07c1c49998bep+6, 0x1.f821e83f2f7fcp+6, -0x1.617716144d918p+5 },
        { 0x1.674b3009e09bcp+5, -0x1.0dcf4d5a8dacfp+7, 0x1.15fde2dbbe587p+7, -0x1.7fc66aadc17d1p+5 },
        { 0x1.8cd7a045a3603p+5, -0x1.262c650b5d414p+7, 0x1.2b11e5870d878p+7, -0x1.9816ede1fc920p+5 },
        { 0x1.a2a97826c16a9p+5, -0x1.3426e134301a7p+7, 0x1.370295af7d399p+7, -0x1.a5b040fd0bf84p+5 },
        { 0x1.9c37df456b075p+5, -0x1.301ac60d86ad2p+7, 0x1.339ee7c1a21cdp+7, -0x1.a1e76f193723bp+5 },
        { 0x1.6755404667b41p+5, -0x1.0f2bdf546d61cp+7, 0x1.1846a20c0258bp+7, -0x1.83a183848fa59p+5 },
        { 0x1.d55d97a3ef162p+4, -0x1.8506c651b21c5p+6, 0x1.b2d5a19eb7f5cp+6, -0x1.3ee7f6c74976dp+5 },
        { 0x1.26b6f46841565p-1, -0x1.b64dd82de7d80p+4, 0x1.a11bdf175a722p+5, -0x1.898249077447fp+4 },
    };
#if DSPARK_DRIVE
    static constexpr Phase factors[32][8] = {
        { 0x1.99999999bcc7bp-4, -0x1.1952969d477b8p-28, -0x1.37fd93895c880p-8, -0x1.40cc27cea0ba1p-8,
          0x1.1111111122c5ap-6, -0x1.1b2a908a74ab2p-31, -0x1.37fd6edab209ap-11, -0x1.40daa31c17c35p-11 },
        { 0x1.999999ed567c7p-4, -0x1.d7706105a70f3p-23, -0x1.37208aafc24b1p-8, -0x1.531f91e75b765p-8,
          0x1.1111113b3ac7cp-6, -0x1.dabb0e89f8ac5p-26, -0x1.371edcb36dc7bp-11, -0x1.534e74ce636d4p-11 },
        { 0x1.99999c79fa093p-4, -0x1.2a25bb87ca30cp-20, -0x1.35483c7fd9c42p-8, -0x1.66c077113432fp-8,
          0x1.111112840485cp-6, -0x1.2c5d115cb7364p-23, -0x1.3543010224921p-11, -0x1.6715094d4a7a4p-11 },
        { 0x1.9999a5864f098p-4, -0x1.b37c19d716787p-19, -0x1.32514f60f1245p-8, -0x1.7bcbd3bc07949p-8,
          0x1.11111713a1d2ep-6, -0x1.b6ecd498a8ef3p-22, -0x1.3245e8ca05630p-11, -0x1.7c4c1a074d13fp-11 },
        { 0x1.9999bc6079609p-4, -0x1.ea31e2c11dc78p-18, -0x1.2e13c54494656p-8, -0x1.9261a7d10feaep-8,
          0x1.1111229a66cfep-6, -0x1.ee4debdd9f90fp-21, -0x1.2dfedce8ef07cp-11, -0x1.93147f1039876p-11 },
        { 0x1.9999ec28c6513p-4, -0x1.d972ad60d0b65p-17, -0x1.286254e5e04c0p-8, -0x1.aaa554d01c1bdp-8,
          0x1.11113ab83b62bp-6, -0x1.dda76bf91de89p-20, -0x1.283fb540c7868p-11, -0x1.ab9291767fe89p-11 },
        { 0x1.999a44c87a469p-4, -0x1.9d66f93db8af3p-16, -0x1.2109a93d66d15p-8, -0x1.c4be092fb2861p-8,
          0x1.1111677ab5be6p-6, -0x1.a149fe4a495e4p-19, -0x1.20d410e464390p-11, -0x1.c5ee9b9369973p-11 },
        { 0x1.999adc1e2b4c1p-4, -0x1.5018104b7c01dp-15, -0x1.17cf82bb84447p-8, -0x1.e0d73b219d8a0p-8,
          0x1.1111b3f6d3f33p-6, -0x1.536f2ec315ddfp-18, -0x1.17806e9acc141p-11, -0x1.e255599a3360dp-11 },
        { 0x1.999bcf6b2ab80p-4, -0x1.031a1b445f142p-14, -0x1.0c71b502e0b60p-8, -0x1.ff21354045575p-8,
          0x1.11122f0453009p-6, -0x1.05d236ddc28dbp-17, -0x1.0c0120257a7b7p-11, -0x1.007c468a070f4p-10 },
        { 0x1.999d451014ed3p-4, -0x1.7f715abe1ab7cp-14, -0x1.fd49f5ae4b45fp-9, -0x1.0fe8dc1017625p-7,
          0x1.1112ec21fd093p-6, -0x1.83b0149053db8p-17, -0x1.fc12233e777f1p-12, -0x1.1107d33b5d14ep-10 },
        { 0x1.999f6ea9d01f8p-4, -0x1.12a4d8eef9999p-13, -0x1.dc27316c2f254p-9, -0x1.21925a283eb28p-7,
          0x1.1114048bf714cp-6, -0x1.15d939b015cb4p-16, -0x1.da80b9eba377cp-12, -0x1.22ec444edc37bp-10 },
        { 0x1.99a28ba43b347p-4, -0x1.7f307baa5d828p-13, -0x1.b4b78a1bfebeap-9, -0x1.34ae90818991dp-7,
          0x1.1115988f2eddfp-6, -0x1.83e5df21ba506p-16, -0x1.b2853fc4c64e6p-12, -0x1.364c355486e49p-10 },
        { 0x1.99a6ec5cbfd2ep-4, -0x1.059061e72c89bp-12, -0x1.861b9655cb216p-9, -0x1.4962fa33f527bp-7,
          0x1.1117d127a6440p-6, -0x1.08f23907fe836p-15, -0x1.833a119346c0bp-12, -0x1.4b4e6ed404d65p-10 },
        { 0x1.99acf5f528bebp-4, -0x1.5ea5986a64850p-12, -0x1.4f53b75ed9ab6p-9, -0x1.5fd9a1e43a38ap-7,
          0x1.111ae1fa9f9c1p-6, -0x1.636a383b033cap-15, -0x1.4b9818fb477efp-12, -0x1.621e7e4610967p-10 },
        { 0x1.99b526fedcf39p-4, -0x1.cee3e5132b746p-12, -0x1.0f3af54676a66p-9, -0x1.7841c9552e63fp-7,
          0x1.111f0bc1ca3d1p-6, -0x1.d5815b5662689p-15, -0x1.0a7167b6352c3p-12, -0x1.7aed671a0454ep-10 },
        { 0x1.99c01d305eb99p-4, -0x1.2d8b4dc7bc02fp-11, -0x1.8901deb67108ap-10, -0x1.92d0ace1a551ep-7,
          0x1.11249f41bc90dp-6, -0x1.32120fa855a4fp-14, -0x1.7cd5b21505934p-13, -0x1.95f27180b67ecp-10 },
        { 0x1.99ce9c633b16cp-4, -0x1.847635e4aeabap-11, -0x1.b68ac65b9c116p-11, -0x1.afc26831a96a9p-7,
          0x1.112c00ec95ee8p-6, -0x1.8a956203e8541p-14, -0x1.97d21b32478b4p-14, -0x1.b36c1cb7fc0a2p-10 },
        { 0x1.99e197282bce6p-4, -0x1.ef915f1113b6fp-11, -0x1.1c469ed306744p-14, -0x1.cf5b02a47b020p-7,
          0x1.1135ad59f35b9p-6, -0x1.f7c35d45ce3cfp-14, 0x1.7e589c2333109p-21, -0x1.d3a13bd224e3ep-10 },
        { 0x1.99fa395300805p-4, -0x1.396e800afa59ep-10, 0x1.af0ef27e553a4p-11, -0x1.f1e7ab56e3afbp-7,
          0x1.11423ec7fb50ep-6, -0x1.3ede628a77546p-13, 0x1.df1906ae0c912p-14, -0x1.f6e2458320414p-10 },
        { 0x1.9a19f4f9335f2p-4, -0x1.898d3a293cc4dp-10, 0x1.e547320a6941bp-10, -0x1.0be0173b37e41p-6,
          0x1.115273e6d437fp-6, -0x1.90b5d5bff90f8p-13, 0x1.018be1e181e7fp-12, -0x1.0ec570b786fb3p-9 },
        { 0x1.9a42927e83b63p-4, -0x1.eaf94eda560b4p-10, 0x1.8e7188457a661p-9, -0x1.20a457e79bbc0p-6,
          0x1.1167384146a00p-6, -0x1.f455f0492a789p-13, 0x1.a0dfab9682343p-12, -0x1.2401dff3d90f2p-9 },
        { 0x1.9a764474c04a5p-4, -0x1.3089277eead8fp-9, 0x1.2129606c50aebp-8, -0x1.3779dca9fadf8p-6,
          0x1.1181aeabcb1cap-6, -0x1.369f10e048d31p-12, 0x1.2c841082db4a8p-11, -0x1.3b62660e01e93p-9 },
        { 0x1.9ab7c04a0782dp-4, -0x1.77efba3fee886p-9, 0x1.88f93be1b23a4p-8, -0x1.50a257f9414f7p-6,
          0x1.11a33e4070cc2p-6, -0x1.7fcec787f9fd5p-12, 0x1.96ec76142b346p-11, -0x1.552be6537924bp-9 },
        { 0x1.9b0a5d0721069p-4, -0x1.ce194ebe8f2f9p-9, 0x1.0066ce97f8f3fp-7, -0x1.6c6962c94c341p-6,
          0x1.11cda294107f3p-6, -0x1.d83c121b1ea07p-12, 0x1.08f3784dfe185p-10, -0x1.71adc5b41394ep-9 },
        { 0x1.9b7239bb8f182p-4, -0x1.1af4d5f62643ep-8, 0x1.45956ff3130acp-7, -0x1.8b26427720005p-6,
          0x1.1203000312c9ap-6, -0x1.2175127761c3ep-11, 0x1.500af93113211p-10, -0x1.9143d1fbf1e65p-9 },
        { 0x1.9bf46dadd798ep-4, -0x1.596d03eab1532p-8, 0x1.9583a230b9ed4p-7, -0x1.ad3e0db829591p-6,
          0x1.1245fd35b0d04p-6, -0x1.61bcdf44d3cb8p-11, 0x1.a24a4a9a3f1edp-10, -0x1.b4589024033bep-9 },
        { 0x1.9c97450649edbp-4, -0x1.a48d02bf8667ap-8, 0x1.f1f100d9e2a01p-7, -0x1.d326477bdd4fdp-6,
          0x1.1299e3528c23ap-6, -0x1.af262b7174c50p-11, 0x1.00c3d52be11a0p-9, -0x1.db680adce009fp-9 },
        { 0x1.9d628d7ef77a2p-4, -0x1.fedc697910860p-8, 0x1.2e77ec9977928p-6, -0x1.fd680d0024798p-6,
          0x1.1302c6ca61f5cp-6, -0x1.062c049305bebp-10, 0x1.37f8a59f40f20p-9, -0x1.0381a0bac5856p-8 },
        { 0x1.9e5ff7bfd67eap-4, -0x1.35b62989030c8p-7, 0x1.6c7b61b8326e8p-6, -0x1.1651fe50ed3dep-5,
          0x1.1385bb431a05fp-6, -0x1.3e45baab5f24dp-10, 0x1.781023812f7cbp-9, -0x1.1bea303815a8dp-8 },
        { 0x1.9f9b938ced008p-4, -0x1.76fbe25e3dc4dp-7, 0x1.b47b4545f235dp-6, -0x1.30cb82f1c9f11p-5,
          0x1.142915fa6e080p-6, -0x1.81d711793040bp-10, 0x1.c298205dc5533p-9, -0x1.3751fca059687p-8 },
        { 0x1.a1246ef3c9d18p-4, -0x1.c5865614825dfp-7, 0x1.041d65d351cf0p-5, -0x1.4e9030d976351p-5,
          0x1.14f4c31603abbp-6, -0x1.d3474e38f2552p-10, 0x1.0cb742f31c7e2p-8, -0x1.562fbf74bf137p-8 },
        { 0x1.a30d636b6b763p-4, -0x1.1210022ab975fp-6, 0x1.34ec9d4e23b06p-5, -0x1.702482bbda216p-5,
          0x1.15f2b3de3d987p-6, -0x1.1ac523ec97d2ep-9, 0x1.3f6a05ff68bb5p-8, -0x1.7910b17ad2e35p-8 },
    };
#endif
#else
    static constexpr int pitchDegree = 4;
    static constexpr int weightDegree = 4;
    static constexpr Phase pitch[32][10] = {
        { 0x1.054fad97bc858p+2, -0x1.f577218668bcep+0, -0x1.3980a978013adp-2, -0x1.2be8087edea5ep-3, -0x1.78d97553fd633p-4,
          0x1.0000000000584p+0, 0x1.ffffffeec46ccp-2, 0x1.555577c011734p-2, 0x1.ffcff75140b63p-3, 0x1.a73a9c13391a3p-3 },
        { 0x1.054fad974b219p+2, -0x1.f5771ff84fa7bp+0, -0x1.3982c6a02b58bp-2, -0x1.2b3d6c614aacdp-3, -0x1.8e0f00063d96ep-4,
          0x1.00000004d8f43p+0, 0x1.ffffeeed387fep-2, 0x1.555b3e567424ep-2, 0x1.fdfe2b118eda8p-3, 0x1.c428292e87103p-3 },
        { 0x1.054fad9116fb4p+2, -0x1.f577140a8ccdep+0, -0x1.398b79c89a165p-2, -0x1.29cfff9560fbfp-3, -0x1.a4d5726c59f69p-4,
          0x1.0000004966851p+0, 0x1.ffff6b2890083p-2, 0x1.5573425757e99p-2, 0x1.fa0dd8b1ef2ccp-3, 0x1.e390b29a70cd7p-3 },
        { 0x1.054fad70c97fdp+2, -0x1.f576e9c4cf2cbp+0, -0x1.39a055510f929p-2, -0x1.27833c3e3d4eep-3, -0x1.bd51ac538ec5cp-4,
          0x1.000001b231c16p+0, 0x1.fffd932377cdcp-2, 0x1.55ad77a613ea3p-2, 0x1.f3a33aa380053p-3, 0x1.02db1304732f0p-2 },
        { 0x1.054fad04b160ap+2, -0x1.f5767edbe10cdp+0, -0x1.39c81c0bf174bp-2, -0x1.2436a48ab21d1p-3, -0x1.d7aca2d77f3d7p-4,
          0x1.00000676f7cbdp+0, 0x1.fff8dbff54c50p-2, 0x1.561db937977a0p-2, 0x1.ea542825d6b39p-3, 0x1.1571432ce934bp-2 },
        { 0x1.054fabea895b2p+2, -0x1.f5759ec8dc70fp+0, -0x1.3a0af9ca48af4p-2, -0x1.1fc52abe332f4p-3, -0x1.f413e86bb9874p-4,
          0x1.0000130de1173p+0, 0x1.ffeedcf91e815p-2, 0x1.56dc9983722bcp-2, 0x1.dda5b3e6738bep-3, 0x1.29b488cac8f94p-2 },
        { 0x1.054fa9760051cp+2, -0x1.f573fdf91a6b7p+0, -0x1.3a72c693e2a7bp-2, -0x1.1a0480214568bp-3, -0x1.095d24aa9931ep-3,
          0x1.00002f6cc6fc9p+0, 0x1.ffdc0d52514edp-2, 0x1.58085e663d653p-2, 0x1.cd095cd4253bcp-3, 0x1.3fd3cb4e2d5bdp-2 },
        { 0x1.054fa48f4b60ap+2, -0x1.f57133e22835cp+0, -0x1.3b0b56b00cb3fp-2, -0x1.12c446404fdc5p-3, -0x1.19ec400952b90p-3,
          0x1.000068bae0db4p+0, 0x1.ffbb713d103c4p-2, 0x1.59c631f6e03e2p-2, 0x1.b7d9bb6d63749p-3, 0x1.580401a440bebp-2 },
        { 0x1.054f9b8795589p+2, -0x1.f56cb3b891732p+0, -0x1.3be2da1a64428p-2, -0x1.09cd1cf0b8d01p-3, -0x1.2bd702ef9530dp-3,
          0x1.0000d394ec234p+0, 0x1.ff8631818ba2cp-2, 0x1.5c439409e354fp-2, 0x1.9d569117b6cdfp-3, 0x1.72811ac62cdcbp-2 },
        { 0x1.054f8be089c10p+2, -0x1.f565c378b03eep+0, -0x1.3d0a4e9246466p-2, -0x1.fdbf0cdf7ad38p-4, -0x1.3f410225e1bb2p-3,
          0x1.00018f0fe8bd3p+0, 0x1.ff331874c0bcbp-2, 0x1.5fb81ae7933b1p-2, 0x1.7ca0193514b00p-3, 0x1.8f8f0e23cd5e7p-2 },
        { 0x1.054f72037b008p+2, -0x1.f55b70dd19193p+0, -0x1.3e960829b9a4fp-2, -0x1.e365330e77ce0p-4, -0x1.545236f601b1dp-3,
          0x1.0002c8b38a0f8p+0, 0x1.feb5ed6c17997p-2, 0x1.6467953a3e5c2p-2, 0x1.54b1746783dbap-3, 0x1.af7b1ba30555dp-2 },
        { 0x1.054f48e3af9a4p+2, -0x1.f54c83c58b5fap+0, -0x1.409e551b75b47p-2, -0x1.c3e4efd3eea06p-4, -0x1.6b37a2a526bfbp-3,
          0x1.0004c1b6748b0p+0, 0x1.fdfea607494c9p-2, 0x1.6aa4a3a4387e5p-2, 0x1.2459fd62e6eaap-3, 0x1.d29d44998a7aap-2 },
        { 0x1.054f098629eb0p+2, -0x1.f5376d72255b8p+0, -0x1.434042caaf03ap-2, -0x1.9e7cf9aaad2f2p-4, -0x1.84240d6be29d2p-3,
          0x1.0007d5dc87542p+0, 0x1.fcf8625420a50p-2, 0x1.72d3e603834b7p-2, 0x1.d46a96a7eee85p-4, 0x1.f95a093b5e8fdp-2 },
        { 0x1.054eaa67abdedp+2, -0x1.f51a33cf1f5e5p+0, -0x1.469e8b31dbbfap-2, -0x1.724e2abde3a24p-4, -0x1.9f50e6325ef87p-3,
          0x1.000c84747350fp+0, 0x1.fb8825ce45e49p-2, 0x1.7d6fdf8143960p-2, 0x1.49432f422af84p-4, 0x1.12123c47cab75p-1 },
        { 0x1.054e1eb7b1aa3p+2, -0x1.f4f257db1e9d2p+0, -0x1.4ae2b3c35d13bp-2, -0x1.3e56610a7dc45p-4, -0x1.bcff497bb19c9p-3,
          0x1.00137c17f74abp+0, 0x1.f98b3b5ba3668p-2, 0x1.8b0dbd96a0fbfp-2, 0x1.46d0ab2f20af0p-5, 0x1.29c0521d852aep-1 },
        { 0x1.054d555c7faf7p+2, -0x1.f4bcb5f22291dp+0, -0x1.503e68f18fe81p-2, -0x1.016a61ede2491p-4, -0x1.dd7937567816dp-3,
          0x1.001daa0443d6fp+0, 0x1.f6d52d5defb52p-2, 0x1.9c6339c45c567p-2, -0x1.0d4a291a4b8afp-7, 0x1.440346c1c56e5p-1 },
        { 0x1.054c37b0f8b40p+2, -0x1.f4755e7503aafp+0, -0x1.56ed245cb67c9p-2, -0x1.745d1544c64e6p-5, -0x1.008980f7115bdp-2,
          0x1.002c4e2257005p+0, 0x1.f32d3465d4691p-2, 0x1.b24ddc9bab924p-2, -0x1.0b44c560f7d4dp-4, 0x1.6132d30910b59p-1 },
        { 0x1.054aa7e8828efp+2, -0x1.f41764dbf6b91p+0, -0x1.5f362f30738bep-2, -0x1.9c3828268bd96p-6, -0x1.141680481e894p-2,
          0x1.0041152f0fd92p+0, 0x1.ee4af6862956cp-2, 0x1.cddbfbec622cfp-2, -0x1.0fdb3e8d888f0p-3, 0x1.81b482bfe1419p-1 },
        { 0x1.05487eff72fb5p+2, -0x1.f39ca2ba4648bp+0, -0x1.696f16c23d699p-2, -0x1.8c13e096eee0ep-10, -0x1.299acae1e9232p-2,
          0x1.005e3ae7ced39p+0, 0x1.e7d2660bf6b90p-2, 0x1.f057e6d57604dp-2, -0x1.b33b37938a2cbp-3, 0x1.a5fe3e8295877p-1 },
        { 0x1.05458a16e0bb9p+2, -0x1.f2fd6b88b6d30p+0, -0x1.75feaf5349802p-2, 0x1.aa4eeaa1ffc26p-6, -0x1.4155cd4c85fc8p-2,
          0x1.0086b6bcfb78bp+0, 0x1.df4e7f93ecef3p-2, 0x1.0daae97510363p-1, -0x1.3a199095071aap-2, 0x1.ce995ea3e8624p-1 },
        { 0x1.05418710aa3a7p+2, -0x1.f2302d25c075fp+0, -0x1.8560c859b5ad0p-2, 0x1.db8e5b8b5da74p-5, -0x1.5b90a2ea0b24cp-2,
          0x1.00be765dea1d1p+0, 0x1.d42a93dd4284cp-2, 0x1.2862a40f405f1p-1, -0x1.ac076203d1680p-2, 0x1.fc2667f5a2c69p-1 },
        { 0x1.053c203334ee8p+2, -0x1.f128f7cd43bf9p+0, -0x1.982abf6ffe850p-2, 0x1.866605a5f6604p-4, -0x1.789fd5a906337p-2,
          0x1.010aaa8d05796p+0, 0x1.c5a9afa4daf5ep-2, 0x1.498380905b0c3p-1, -0x1.19490145f39ddp-1, 0x1.17b0ce1022229p+0 },
        { 0x1.0534e68ab35e5p+2, -0x1.efd8e6bc97581p+0, -0x1.af112bb92dd0bp-2, 0x1.1bfb1a35ebf10p-3, -0x1.98e57bb1e4ce6p-2,
          0x1.01722c2b395d8p+0, 0x1.b2db90ee50eb2p-2, 0x1.72843fe70a864p-1, -0x1.68c35c84c5bd0p-1, 0x1.3494495caadb3p+0 },
        { 0x1.052b4aa60f412p+2, -0x1.ee2d60aae2f14p+0, -0x1.caeeec284de6cp-2, 0x1.8351fd350f849p-3, -0x1.bcd3c9aea177fp-2,
          0x1.01fe0174d7c49p+0, 0x1.9a8e6a2ef3da5p-2, 0x1.a5337c008b05ap-1, -0x1.c6bcd26bf04cdp-1, 0x1.55408fac6f654p+0 },
        { 0x1.051e932db9b02p+2, -0x1.ec0f24836f69ep+0, -0x1.eccdf9040b144p-2, 0x1.fbb26ef4cc381p-3, -0x1.e4f03679ab2eap-2,
          0x1.02ba0e36d8cb7p+0, 0x1.7b3c744ab68c7p-2, 0x1.e3cddb74dbd7ep-1, -0x1.1afce07cbd711p+0, 0x1.7a50ee6287f72p+0 },
        { 0x1.050dd0a78e33dp+2, -0x1.e96113292a023p+0, -0x1.0af93b07c59d7p-1, 0x1.4408c0e6866f6p-2, -0x1.08ebaa8a46b64p-1,
          0x1.03b5fd9e91a0dp+0, 0x1.52f3f9dce6019p-2, 0x1.188d37bb9e456p+0, -0x1.5cead3ac47f3bp+0, 0x1.a47e67caf1f92p+0 },
        { 0x1.04f7cd8059a40p+2, -0x1.e5fea2207fc34p+0, -0x1.23f454c557586p-1, 0x1.95fccb870fd9bp-2, -0x1.2220ca338e4dap-1,
          0x1.0506799e4677ep+0, 0x1.1f380fd32847ep-2, 0x1.4847904e4d71ap+0, -0x1.ab33d2b4dbabep+0, 0x1.d4a65ae391433p+0 },
        { 0x1.04daf9235afedp+2, -0x1.e1b9dc53c76e9p+0, -0x1.424b582b8ed03p-1, 0x1.f5d617522cb4ap-2, -0x1.3e84912d9895ap-1,
          0x1.06c6cb55a9507p+0, 0x1.b9af180478736p-3, 0x1.833fd9d9f6658p+0, -0x1.042c3d3621844p+1, 0x1.05e971f4c54fbp+1 },
        { 0x1.04b54c79860b8p+2, -0x1.dc58cd101a8b6p+0, -0x1.67298706bf780p-1, 0x1.33131ea52a1b1p-1, -0x1.5e98a157ff837p-1,
          0x1.091b0a661c2cdp+0, 0x1.0f6dced9d2f5fp-3, 0x1.cc2d693986669p+0, -0x1.3bb61b9ade15ap+1, 0x1.25a2bbf079747p+1 },
        { 0x1.04842590e5373p+2, -0x1.d59224db43ee3p+0, -0x1.9400cbf01320dp-1, 0x1.7505530b08053p-1, -0x1.82f7c18e92815p-1,
          0x1.0c330feb1ed78p+0, 0x1.a887c5bda74d5p-6, 0x1.133e6f704e494p+1, -0x1.7e1dcf8813cd6p+1, 0x1.4a42346b65778p+1 },
        { 0x1.04441755fdf75p+2, -0x1.cd08d6779ba8fp+0, -0x1.ca9c5e8dcf71ap-1, 0x1.c2a7735cdfccdp-1, -0x1.ac5bac4744587p-1,
          0x1.104e76ee328bep+0, -0x1.c64cbe8b6f58bp-4, 0x1.4b424191419afp+1, -0x1.cdbf185fb7c33p+1, 0x1.74b61e41bbfeep+1 },
        { 0x1.03f0a91ae4d2ap+2, -0x1.c2465244effd4p+0, -0x1.069c79b38d755p+0, 0x1.0f26351d35d1ep+0, -0x1.dba46ffb8345dp-1,
          0x1.15c21289057a2p+0, -0x1.258de318d60e8p-2, 0x1.90e4c49cf144fp+1, -0x1.16c5d34c28eddp+2, 0x1.a623090a4f5a8p+1 },
    };
    static constexpr Phase weight[36][5] = {
        { -0x1.63817f9866a92p+5, 0x1.6f357d1647be5p+7, -0x1.2ba0b63231186p+8, 0x1.d055ff925e595p+7, -0x1.1b8bd5ef2f200p+6 },
        { -0x1.53e95eac43fcep+5, 0x1.59068eba567fap+7, -0x1.13f5b5ac1c3f4p+8, 0x1.a3713dbf635bcp+7, -0x1.f739987132926p+5 },
        { -0x1.458d9b55639eep+5, 0x1.450b57a8d8c46p+7, -0x1.fe359bb056cf9p+7, 0x1.7cbe8c35bf409p+7, -0x1.c15e5c888cfe9p+5 },
        { -0x1.3862e4c8157fbp+5, 0x1.331c6debabc60p+7, -0x1.d99225f0debd2p+7, 0x1.5b7997f677923p+7, -0x1.940d72355a900p+5 },
        { -0x1.2c62a9694dd5cp+5, 0x1.231b32bf11830p+7, -0x1.b98da81647d40p+7, 0x1.3f01dac331c35p+7, -0x1.6e159da4bfc66p+5 },
        { -0x1.218b5947497c3p+5, 0x1.14f171830ff77p+7, -0x1.9dcc4e248aa11p+7, 0x1.26d527128b341p+7, -0x1.4e7ffaa27dabdp+5 },
        { -0x1.17e0ccf04c438p+5, 0x1.089136f0dfc11p+7, -0x1.8607a124b5e6ap+7, 0x1.128b5b67c8f49p+7, -0x1.3485cfee98f51p+5 },
        { -0x1.0f6cd2d71f12bp+5, 0x1.fbe9b9677a08ep+6, -0x1.720cefcb69839p+7, 0x1.01d30235d49bfp+7, -0x1.1f888afbf4501p+5 },
        { -0x1.083fe53c65843p+5, 0x1.ea3e8b899ec5ap+6, -0x1.61bc385a17a36p+7, 0x1.e8dd5de5c73f7p+6, -0x1.0f0b6a06d9acep+5 },
        { -0x1.027209857ae19p+5, 0x1.dc388e3cd3bc7p+6, -0x1.55077d17791cep+7, 0x1.d465e16b92adap+6, -0x1.02ae73e1ca588p+5 },
        { -0x1.fc47af0170f87p+4, 0x1.d2026c2672a84p+6, -0x1.4bf26b9e7e4e5p+7, 0x1.c6096df39ffcfp+6, -0x1.f454dcdcae304p+4 },
        { -0x1.f6ff450722e67p+4, 0x1.cbdb223c2b99fp+6, -0x1.46923a7ddbd55p+7, 0x1.bdb00be9dfb88p+6, -0x1.ea9b1f743beebp+4 },
        { -0x1.f5756c9c5f92ap+4, 0x1.ca17608111b99p+6, -0x1.450d96ee4dd25p+7, 0x1.bb5da9b75e1d5p+6, -0x1.e7f1557506812p+4 },
        { -0x1.f82d188740493p+4, 0x1.cd22bab4253e3p+6, -0x1.479c6bc2a7e26p+7, 0x1.bf2fd136841d8p+6, -0x1.ec392f312aedap+4 },
        { -0x1.ffc38fbb548d1p+4, 0x1.d580419f519e5p+6, -0x1.4e87301ead77fp+7, 0x1.c95adf05e9933p+6, -0x1.f76f1f708b3eep+4 },
        { -0x1.0678a6e401e3cp+5, 0x1.e3c9df6e51fbdp+6, -0x1.5a2543863d058p+7, 0x1.da26178c6cb7fp+6, -0x1.04d225b5cb6c8p+5 },
        { -0x1.10445c3c78953p+5, 0x1.f8ad7246b1ea5p+6, -0x1.6ad99f02168c7p+7, 0x1.f1e5b0c289238p+6, -0x1.117b672b72384p+5 },
        { -0x1.1db87960521f5p+5, 0x1.0a730850e51c7p+7, -0x1.810cc730ad250p+7, 0x1.0878c10617663p+7, -0x1.21c38dcc69422p+5 },
        { -0x1.2f4d0c5afc41cp+5, 0x1.1c97861dfa29ap+7, -0x1.9d226423a7bd0p+7, 0x1.1bcb3bc4a09b5p+7, -0x1.35b46a8306addp+5 },
        { -0x1.45735a2407ad7p+5, 0x1.3316859815a50p+7, -0x1.bf681ffb4c1aep+7, 0x1.3300094a5db6ap+7, -0x1.4d46617892c55p+5 },
        { -0x1.608202301a364p+5, 0x1.4e23dfc53b9edp+7, -0x1.e7fa543b4f712p+7, 0x1.4e0b0b4e2387cp+7, -0x1.685059302776ap+5 },
        { -0x1.8093b8892b737p+5, 0x1.6db61528bbac5p+7, -0x1.0b4cc06d17b0fp+8, 0x1.6ca471b24c3b7p+7, -0x1.86705fa2b2ccap+5 },
        { -0x1.a5516b893d26cp+5, 0x1.9155d34a3f920p+7, -0x1.2534b0d4ee881p+8, 0x1.8e2265ce46e05p+7, -0x1.a6e9f48eb0cbfp+5 },
        { -0x1.cd9d59c871ae3p+5, 0x1.b7d36f84b5f46p+7, -0x1.40c7c788d8ea9p+8, 0x1.b140e8b83c288p+7, -0x1.c875d83f058cbp+5 },
        { -0x1.f7100fe3acf71p+5, 0x1.ded67e78d84d8p+7, -0x1.5c51e7872f4cbp+8, 0x1.d3d0c5a207b22p+7, -0x1.e8fdf2a30f4cbp+5 },
        { -0x1.0e9924c93cb75p+6, 0x1.011bab2054a46p+8, -0x1.74efcb4fbbf45p+8, 0x1.f2445342e0282p+7, -0x1.029f3a969f9ffp+6 },
        { -0x1.1c2bab9be5bf7p+6, 0x1.0d8697a2f47f0p+8, -0x1.85fa8b0021159p+8, 0x1.038744a7151c7p+8, -0x1.0c220210a2093p+6 },
        { -0x1.1df9d86a7d32dp+6, 0x1.0f2b40e9206a7p+8, -0x1.8838cf21cb375p+8, 0x1.04e3aa863c569p+8, -0x1.0d5f08903437bp+6 },
        { -0x1.0a2283fde20d5p+6, 0x1.fb1e2b22f8d41p+7, -0x1.70c6e8b8398e4p+8, 0x1.ee088dc9e7bc4p+7, -0x1.010eea3c88335p+6 },
        { -0x1.a321aa6ff94f9p+5, 0x1.9803259a192bcp+7, -0x1.2faa93d66a083p+8, 0x1.a1fc4401e7106p+7, -0x1.bf7fbc54eb79bp+5 },
        { -0x1.77ae09cbd1d8ep+4, 0x1.a035480755322p+6, -0x1.5c27ccb452f0cp+7, 0x1.0ca48246451d8p+7, -0x1.3e6aa301bde71p+5 },
        { 0x1.c39335aa682cfp+4, -0x1.215767e703e2cp+6, 0x1.9ca491451c852p+5, 0x1.80d0917dab1dbp+2, -0x1.8e2ff8022b111p+3 },
        { 0x1.c7493f16be798p+6, -0x1.68887ed5d7c29p+8, 0x1.9f749e86dc0d4p+8, -0x1.8c5b0361c7cfep+7, 0x1.e868695af7b57p+4 },
        { 0x1.efefac0284143p+7, -0x1.932c574e0f5c6p+9, 0x1.e586f5d11b027p+9, -0x1.f9ec36f8d1e0bp+8, 0x1.79cb04f90a999p+6 },
        { 0x1.c0c11606637f7p+8, -0x1.6e4688546135fp+10, 0x1.bd631cb6e5d5dp+10, -0x1.da8f4e3d3f567p+9, 0x1.72a9253aca50fp+7 },
        { 0x1.7021c8cdeb205p+9, -0x1.2b8fc2aeb402bp+11, 0x1.6c20d5d44cb3ep+11, -0x1.86023e19047e2p+10, 0x1.35066c3bf5dfep+8 },
    };
#if DSPARK_DRIVE
    static constexpr Phase factors[32][10] = {
        { 0x1.99999999997b2p-4, 0x1.7d0645f44ad2ap-36, -0x1.3813b0c796406p-8, -0x1.37f251096e7dcp-8, -0x1.1b598b3ffbf5dp-8,
          0x1.1111111111019p-6, 0x1.82be51736d516p-39, -0x1.3813b17e2d9e7p-11, -0x1.37f1d1dcbec8bp-11, -0x1.1d3950f8a2c9ep-11 },
        { 0x1.99999997ecb1ep-4, 0x1.79a78e8f69695p-28, -0x1.381bacd42db94p-8, -0x1.36b05c3ed6ccfp-8, -0x1.2f5802bb78a50p-8,
          0x1.111111103742ep-6, 0x1.7f8bca8d333a8p-31, -0x1.381bcd5921d1ep-11, -0x1.36aadedacc7aep-11, -0x1.3186dd8443477p-11 },
        { 0x1.9999998038b45p-4, 0x1.9bafb3adb8c79p-25, -0x1.383ce397f254bp-8, -0x1.33f71c5213c82p-8, -0x1.450fe9ab8684dp-8,
          0x1.111111042bbf2p-6, 0x1.a25cc32d278b9p-28, -0x1.383d8e70b6bd2p-11, -0x1.33e64c41ddfefp-11, -0x1.4798e3f1e5523p-11 },
        { 0x1.999999036db30p-4, 0x1.ad72978082d94p-23, -0x1.388d6bc6b0c38p-8, -0x1.2f86d3d68429ep-8, -0x1.5caec5a570c68p-8,
          0x1.111110c4b58fap-6, 0x1.b4af3c049cb82p-26, -0x1.388f75c264605p-11, -0x1.2f62af3f1fbb6p-11, -0x1.5f9e7e2e989c4p-11 },
        { 0x1.9999975d10642p-4, 0x1.3c2f555d0aad7p-21, -0x1.3928c603a6616p-8, -0x1.2915db0195d73p-8, -0x1.76679df44b545p-8,
          0x1.11110fedc1686p-6, 0x1.41b864af2d5b6p-24, -0x1.392d9506a1b93p-11, -0x1.28d4572cffe37p-11, -0x1.79cc863e37bcbp-11 },
        { 0x1.99999301c728cp-4, 0x1.7b7aa11ce01f6p-20, -0x1.3a30fb7efd0efp-8, -0x1.204f018fa584dp-8, -0x1.9273c084845c4p-8,
          0x1.11110db5b263dp-6, 0x1.826102675433bp-23, -0x1.3a3ab819e7a15p-11, -0x1.1fe39c91dd022p-11, -0x1.965e65b2d6dd9p-11 },
        { 0x1.999989302eba3p-4, 0x1.8e1196457f504p-19, -0x1.3bcff76fce526p-8, -0x1.14cfa7565415fp-8, -0x1.b113a62b7963fp-8,
          0x1.111108b45be36p-6, 0x1.95958d3db92dcp-22, -0x1.3be1cc0ac5248p-11, -0x1.142ae2c3a0b37p-11, -0x1.b59706768c867p-11 },
        { 0x1.9999755af6a3ep-4, 0x1.7b9c370a6e970p-18, -0x1.3e3928112584bp-8, -0x1.06257d4992989p-8, -0x1.d28ffbed43d43p-8,
          0x1.1110fe95f4955p-6, 0x1.830ce61ea8b0ap-21, -0x1.3e57912b1437bp-11, -0x1.05343d0c123b3p-11, -0x1.d7c1eaf098452p-11 },
        { 0x1.99995060acd89p-4, 0x1.5139ebdb6ed3bp-17, -0x1.41ab76afea4a7p-8, -0x1.e797bb61139a0p-9, -0x1.f73ad804aaec3p-8,
          0x1.1110ebb3f526bp-6, 0x1.5816161d7e47bp-20, -0x1.41dca89abcbb7p-11, -0x1.e4ed49d207317p-12, -0x1.fd3474c7bcbd5p-11 },
        { 0x1.99990f8244f7fp-4, 0x1.1b9f2b30c8374p-16, -0x1.4673a9f6e2bd4p-8, -0x1.ba514d143eeb0p-9, -0x1.0fb89169bfde3p-7,
          0x1.1110ca8c10dcep-6, 0x1.219be57344a12p-19, -0x1.46c011a05fc3fp-11, -0x1.b6a555fd9a3bfp-12, -0x1.1327b1815f024p-10 },
        { 0x1.9998a30510cefp-4, 0x1.c8ce8d0dcb063p-16, -0x1.4cef4a2e336e7p-8, -0x1.8310f8ffcbdfep-9, -0x1.25ce1eca4058bp-7,
          0x1.1110930b2bef0p-6, 0x1.d2cfea6c56534p-19, -0x1.4d622ffcef969p-11, -0x1.7e1d0eb0cbdd4p-12, -0x1.29c0490f62957p-10 },
        { 0x1.9997f4673f161p-4, 0x1.6325c5d853588p-15, -0x1.559024d43502ap-8, -0x1.4034ae0d1279fp-9, -0x1.3e19f95fb6e18p-7,
          0x1.1110399f39a26p-6, 0x1.6b37a389467a0p-18, -0x1.56387a7f4d256p-11, -0x1.39a2cebc678e0p-12, -0x1.42a2857c0ae79p-10 },
        { 0x1.9996e406a551dp-4, 0x1.0c35de261660ap-14, -0x1.60e09420085e5p-8, -0x1.dfa8bc814ef93p-10, -0x1.58e05f52f9ea3p-7,
          0x1.110fadff0c10bp-6, 0x1.128838dacad21p-17, -0x1.61d1f8cd845ddp-11, -0x1.ce7740c172ea8p-13, -0x1.5e15b8182b248p-10 },
        { 0x1.9995461012928p-4, 0x1.8b63e941a9612p-14, -0x1.6f88b80d6be91p-8, -0x1.1f6a84fcdb61ap-10, -0x1.766f4102bfc99p-7,
          0x1.110ed992102f9p-6, 0x1.950e698f0e4cap-17, -0x1.70dcc116093e7p-11, -0x1.092b897eea32dp-13, -0x1.7c6b6e9d79575p-10 },
        { 0x1.9992de80f60e5p-4, 0x1.1d8337b54f7aap-13, -0x1.8254da0fd351cp-8, -0x1.d3a8f020b8211p-13, -0x1.971fda24a6081p-7,
          0x1.110d9d5b50d93p-6, 0x1.24c066ce5d9acp-16, -0x1.842cb2bbdff4ep-11, -0x1.df0ff39acb441p-17, -0x1.9e01274952778p-10 },
        { 0x1.998f5bf4d4b6fp-4, 0x1.952be8ef1d0f2p-13, -0x1.9a3d432eb01f9p-8, 0x1.aab3e5961cccfp-11, -0x1.bb58981bfb8b8p-7,
          0x1.110bcf4268a3cp-6, 0x1.9fd341fe700e1p-16, -0x1.9cc3badbcdfdfp-11, 0x1.f33dd7376bc63p-14, -0x1.c3425807bb910p-10 },
        { 0x1.998a50e2977e2p-4, 0x1.1b2fe7ce3a212p-12, -0x1.b86fdf05f31fep-8, 0x1.0b9d493feab2dp-9, -0x1.e38f5e07e42c7p-7,
          0x1.11093689949d6p-6, 0x1.22e8bbce7b544p-15, -0x1.bbdc03c50b6bdp-11, 0x1.22879742592b3p-12, -0x1.ecaada98b8d45p-10 },
        { 0x1.99832ad1731aep-4, 0x1.86ba1a6d1bd78p-12, -0x1.de5c1e3161999p-8, 0x1.c9d80721e5f04p-9, -0x1.08261d8069155p-6,
          0x1.11058730f3ca7p-6, 0x1.91c69b6e0ee03p-15, -0x1.e2f48a8975a93p-11, 0x1.e6a453513204ep-12, -0x1.0d64e9f8262b6p-9 },
        { 0x1.997926e7b821ap-4, 0x1.0a83e1c72a19ap-11, -0x1.06e0d4d6bbd9fp-7, 0x1.5532b2a50fed8p-8, -0x1.2116560196d17p-6,
          0x1.11005bf2e5abep-6, 0x1.1254a5f5aa1c2p-14, -0x1.09f05bb7f0449p-10, 0x1.67360938bca4ap-11, -0x1.272299499335ap-9 },
        { 0x1.996b430416540p-4, 0x1.6801fc5e977f7p-11, -0x1.24615074d4363p-7, 0x1.d99e1da2914d0p-8, -0x1.3cf3c4b567dd4p-6,
          0x1.10f92e6ab420ap-6, 0x1.72f4c48635ceap-14, -0x1.286de0e22f91dp-10, 0x1.f011079c40cd3p-11, -0x1.43eef35c6222bp-9 },
        { 0x1.99582a4f7486ap-4, 0x1.e21f8c2b1504dp-11, -0x1.48fd284e68b88p-7, 0x1.3adccae1429fcp-7, -0x1.5c28e409c0181p-6,
          0x1.10ef4cd2e56d0p-6, 0x1.f15452e862caep-14, -0x1.4e507041dd563p-10, 0x1.48cebc615c08cp-10, -0x1.643a7fff2c045p-9 },
        { 0x1.993e1bdc7a4f2p-4, 0x1.4068bf60f24a8p-10, -0x1.764cca7410b0bp-7, 0x1.96df471757b5cp-7, -0x1.7f32205e36c77p-6,
          0x1.10e1cc9876d04p-6, 0x1.4ae3fe3b3dd34p-13, -0x1.7d44ca0fe6f3dp-10, 0x1.a8276a08a2c65p-10, -0x1.8888f409b4a84p-9 },
        { 0x1.991ac9720a189p-4, 0x1.a7165627b94aap-10, -0x1.ae4539b5879bdp-7, 0x1.01ae7deee2503p-6, -0x1.a6a15ef7824c1p-6,
          0x1.10cf78bf4f8b6p-6, 0x1.b57185123ce4cp-13, -0x1.b759dc12daf20p-10, 0x1.0c5e7607298e9p-9, -0x1.b175006bd0090p-9 },
        { 0x1.98eb2bfbb3bb3p-4, 0x1.15be63d965646p-9, -0x1.f34e788a44802p-7, 0x1.41aea72b78a2ap-6, -0x1.d3225133a0ca9p-6,
          0x1.10b6babc24cd2p-6, 0x1.1f853f2a5cd22p-12, -0x1.ff18c71823c5cp-10, 0x1.4ee19cc80e776p-9, -0x1.dfb500012f259p-9 },
        { 0x1.98ab4a3e7e1bep-4, 0x1.6adc9b03a78cdp-9, -0x1.242ff181670f2p-6, 0x1.8d42bab5239a1p-6, -0x1.02bfe44d203bbp-5,
          0x1.10957befe6172p-6, 0x1.781d3889315bfp-12, -0x1.2bd1a86f8fd89p-9, 0x1.9d8b868a65b6ap-9, -0x1.0a105f0aedb3cp-8 },
        { 0x1.9855ed42901e3p-4, 0x1.d80e436669422p-9, -0x1.5892198279fc6p-6, 0x1.e69e557e69ac4p-6, -0x1.1f5527d808922p-5,
          0x1.1068fd4c0df78p-6, 0x1.e9f22e28223c8p-12, -0x1.626d538b0a105p-9, 0x1.fab28225415b2p-9, -0x1.27dc5042544c4p-8 },
        { 0x1.97e43c42f4f53p-4, 0x1.31f2b67066dbbp-8, -0x1.9913bc7ea3e61p-6, 0x1.28366eed4eefcp-5, -0x1.3fe02fdd22f5dp-5,
          0x1.102da1c3f58e0p-6, 0x1.3dfb820aad430p-11, -0x1.a5c87ae2a0d18p-9, 0x1.3496beed257acp-8, -0x1.49d74b75c7448p-8 },
        { 0x1.974d37b5c0667p-4, 0x1.8b62db4fd9d74p-8, -0x1.e8890a7c7bdc8p-6, 0x1.66f72c0fc62d6p-5, -0x1.650c53583ec98p-5,
          0x1.0fdea6f3da24ap-6, 0x1.9b87fa74cba3fp-11, -0x1.f8e494f614748p-9, 0x1.7639aa577b950p-8, -0x1.70b8a75249eacp-8 },
        { 0x1.968507dd9065bp-4, 0x1.fdb63e11f8baep-8, -0x1.253d312f0f134p-5, 0x1.b18e0bd49c804p-5, -0x1.8fa77a7fca0b1p-5,
          0x1.0f75c5ad7d707p-6, 0x1.09a965d3b65d5p-10, -0x1.2fc257a600d3ap-8, 0x1.c4615dfa9473cp-8, -0x1.9d5d29f1cf1c8p-8 },
        { 0x1.957c0ef0eca88p-4, 0x1.47e90a6e6e95ep-7, -0x1.61aad1de676bdp-5, 0x1.0535edea265cdp-4, -0x1.c0aa4e06b3b6fp-5,
          0x1.0eeab1ae019f5p-6, 0x1.5659be8e75d43p-10, -0x1.6f3181e330dc8p-8, 0x1.10d55fe608878p-7, -0x1.d0cfffcde7a5bp-8 },
        { 0x1.941da8ae37e93p-4, 0x1.a54c6ddae27f7p-7, -0x1.ac57442639667p-5, 0x1.3a49e75a0a7fcp-4, -0x1.f942a4e10c2d3p-5,
          0x1.0e326c5133279p-6, 0x1.b892d827d9f0fp-10, -0x1.bdbb87d7c4998p-8, 0x1.48a8aae34859bp-7, -0x1.062b175d0384ep-7 },
        { 0x1.924e78597d05cp-4, 0x1.0e6220fc1250fp-6, -0x1.0464c896db9dep-4, 0x1.79e15bb74dd78p-4, -0x1.1d70728557763p-4,
          0x1.0d3e592da351bp-6, 0x1.1b3d515f73bb1p-9, -0x1.0f9476787ceb5p-7, 0x1.8bad238e1a2dfp-7, -0x1.28bea760643c7p-7 },
    };
#endif
#endif

    // Keep every product rounded identically in a block and on its own.
    static DSPARK_OSC_INLINE Phase curveSum(Phase base, Phase arg, Phase coeff) noexcept
    {
        Phase p = arg * coeff;
        DSPARK_OSC_ROUNDED(p);
        return base + p;
    }

    template <int Degree>
    static DSPARK_OSC_INLINE Phase evaluate(const Phase* c, Phase x) noexcept
    {
        const Phase z = x * x;
        const Phase low = curveSum(c[0], x, c[1]);
        if constexpr (Degree == 2) return curveSum(low, z, c[2]);
        else
        {
            Phase high = curveSum(c[2], x, c[3]);
            if constexpr (Degree == 4) high = curveSum(high, z, c[4]);
            return curveSum(low, z, high);
        }
    }

    [[nodiscard]] static DSPARK_OSC_INLINE int rowFor(std::uint64_t step) noexcept
    {
        return std::min(static_cast<int>(step >> 46), 31);
    }

    template <bool Decay>
    [[nodiscard]] static DSPARK_OSC_INLINE Phase inRow(int row, Phase inc) noexcept
    {
        return evaluate<pitchDegree>(pitch[row] + (Decay ? pitchDegree + 1 : 0), inc);
    }

    template <bool Decay>
    [[nodiscard]] static DSPARK_OSC_INLINE Phase triangleCurveAt(Phase inc) noexcept
    {
        return inRow<Decay>(std::min(static_cast<int>(inc * pitchScale), 31), inc);
    }

    template <bool Decay>
    [[nodiscard]] static DSPARK_OSC_INLINE Phase gridAt(std::uint64_t d, Phase inc) noexcept
    {
        return inRow<Decay>(rowFor(d), inc);
    }

#if DSPARK_DRIVE
    // With L = -log(1-d)/d the two rows interpolate (1-d)L^2 times
    // the parabolic moment and its difference from the triangular one.
    // Keep d outside so that a stopped step contributes exactly zero.
    [[nodiscard]] static DSPARK_OSC_INLINE Phase driveAt(int row, Phase inc, Phase blend) noexcept
    {
        const Phase* c = factors[row];
        const Phase base = evaluate<pitchDegree>(c, inc);
        const Phase diff = evaluate<pitchDegree>(c + pitchDegree + 1, inc);
        return inc * curveSum(base, -blend, diff);
    }
#endif

    // Find the least positive double d whose rounded quotient low / d
    // is at most the specified harmonic. Recheck the two neighbours of
    // the rounded inverse at setup, including the case of a tie.
    static constexpr Phase firstAt(Phase low, Phase harmonic) noexcept
    {
        const Phase at = low / harmonic;
        const auto bits = std::bit_cast<std::uint64_t>(at);
        if (low / at > harmonic) return std::bit_cast<Phase>(bits + 1);
        const Phase prior = std::bit_cast<Phase>(bits - 1);
        return low / prior <= harmonic ? prior : at;
    }

    struct Band
    {
        Phase low, three, five, seven;
    };

    static constexpr Band bandFor(double rate) noexcept
    {
        const Phase low = rate <= 40000.0 ? 0.5 : 1.0 - 20000.0 / rate;
        return {low, firstAt(low, 3.0), firstAt(low, 5.0), firstAt(low, 7.0)};
    }

    static DSPARK_OSC_INLINE Phase folded(Phase inc, const Band& band) noexcept
    {
        if (inc >= band.three) return 3.0 * inc;
        if (inc >= band.five) return 5.0 * inc;
        if (inc >= band.seven) return 7.0 * inc;
        const auto first = static_cast<std::int64_t>(std::ceil(band.low / inc));
        return static_cast<Phase>(first | 1) * inc;
    }

    [[nodiscard]] static DSPARK_OSC_INLINE Phase weightAt(int row, Phase f) noexcept
    {
        return std::clamp(evaluate<weightDegree>(weight[row - weightScale * 11 / 16], f), 0.0, 1.0);
    }

    static DSPARK_OSC_INLINE Phase triangleBlendAt(Phase inc, const Band& band) noexcept
    {
        if (!(inc > 0.0 && inc < 0.5)) return 0.0;
        if (band.low + 2.0 * inc < 0.6875) return 0.0;
        const Phase f = folded(inc, band);
        if (!(f > 0.7 && f <= 2.0 - band.low && f < 1.25)) return 0.0;
        return weightAt(static_cast<int>(f * weightScale), f);
    }

    // Return a single coefficient row only if both endpoints and the
    // full interval between them use it. The odd index is monotone and
    // the folded harmonic is monotone where that index stays constant.
    struct Interval
    {
        int row = 0;
        Phase odd = 0.0;
    };

    static DSPARK_OSC_INLINE Phase firstOdd(Phase d, const Band& band) noexcept
    {
        if (d >= band.three) return 3.0;
        if (d >= band.five) return 5.0;
        if (d >= band.seven) return 7.0;
        const auto first = static_cast<std::int64_t>(std::ceil(band.low / d));
        return static_cast<Phase>(first | 1);
    }

    static DSPARK_OSC_INLINE bool share(Interval& result, Phase a, Phase b, const Band& band) noexcept
    {
        result.odd = 0.0;
        if (!(a > 0.0 && b < 0.5)) return false;
        if (band.low + 2.0 * b < 0.6875) return true;
        const Phase first = firstOdd(a, band);
        if (first != firstOdd(b, band)) return false;
        Phase lo = a * first;
        Phase hi = b * first;
        DSPARK_OSC_ROUNDED(lo);
        DSPARK_OSC_ROUNDED(hi);
        if (hi <= 0.7 || lo > 2.0 - band.low || lo >= 1.25) return true;
        if (!(lo > 0.7 && hi <= 2.0 - band.low && hi < 1.25)) return false;
        result.row = static_cast<int>(lo * weightScale);
        if (result.row != static_cast<int>(hi * weightScale)) return false;
        result.odd = first;
        return true;
    }

    static DSPARK_OSC_INLINE Phase weightIn(Phase inc, const Interval& x) noexcept
    {
        return x.odd == 0.0 ? 0.0 : weightAt(x.row, inc * x.odd);
    }

#if DSPARK_EDGES != 0
    // In x = +/- lambda s the error enters the two corners weighted
    // by s^4. The positive half also supplies the integrator drive.
    // These are power coefficients after weighted exchange on the
    // two half intervals. First the positive side, then the negative.
#if DSPARK_EDGES == 1
    static constexpr int cornerBands = 1;
    static constexpr int cornerTerms = 5;
    static constexpr Phase corner[cornerBands][2 * cornerTerms] = {
        { 0x1.55555c16af137p-5, 0x1.110eda9dba968p-7, 0x1.6c8d0d74067a2p-10, 0x1.957f3c3cdf533p-13, 0x1.05daef381b736p-15,
          0x1.55554fbfbeddcp-5, 0x1.110f5d7e1370fp-7, 0x1.6bbecd866d37bp-10, 0x1.983467dd54372p-13, 0x1.4b50d09fe25cep-16 },
    };
#elif DSPARK_EDGES == 2
    static constexpr int cornerBands = 4;
    static constexpr int cornerTerms = 4;
    static constexpr Phase corner[cornerBands][2 * cornerTerms] = {
        { 0x1.5555550990eb7p-5, 0x1.11116834c0d87p-7, 0x1.6bd8cecfc0315p-10, 0x1.b158485f74df5p-13,
          0x1.55555509d1547p-5, 0x1.1110bc3475af1p-7, 0x1.6bdb20c63c58dp-10, 0x1.8f7b2b688cb88p-13 },
        { 0x1.555542a3f3ba8p-5, 0x1.11179c428034ap-7, 0x1.6a7436fd15352p-10, 0x1.cc4e8b6872561p-13,
          0x1.5555452e51213p-5, 0x1.110b67f260367p-7, 0x1.6aa964e2fad77p-10, 0x1.785ffec6e9c20p-13 },
        { 0x1.5554a8c39b193p-5, 0x1.1133be392cadfp-7, 0x1.6716c00188397p-10, 0x1.ee396ad4fa359p-13,
          0x1.5554d3cc3709dp-5, 0x1.10f6b1bce971ap-7, 0x1.682f762ba2747p-10, 0x1.5f6a797796754p-13 },
        { 0x1.555187d75e279p-5, 0x1.11918b76868f0p-7, 0x1.5fefc10d8257cp-10, 0x1.0df846fe22ea6p-12,
          0x1.5552f8dd3994ap-5, 0x1.10bead6b23c14p-7, 0x1.63e2b92c3c050p-10, 0x1.43c2542d16d28p-13 },
    };
#elif DSPARK_EDGES == 3
    static constexpr int cornerBands = 8;
    static constexpr int cornerTerms = 4;
    static constexpr Phase corner[cornerBands][2 * cornerTerms] = {
        { 0x1.5555555134a3ap-5, 0x1.11111ad52cb90p-7, 0x1.6c086e70e8097p-10, 0x1.a85af2b44a7d5p-13,
          0x1.5555555134ef7p-5, 0x1.1111076a8fccbp-7, 0x1.6c08af8fcf452p-10, 0x1.97fdcd8a3044bp-13 },
        { 0x1.5555547a22467p-5, 0x1.1111b4ed4c91ep-7, 0x1.6bbef7b2160b5p-10, 0x1.b41ecfcc6b00ap-13,
          0x1.555554882cad0p-5, 0x1.111077b0942fep-7, 0x1.6bc4463ab25bap-10, 0x1.8d0bb1bb3653ap-13 },
        { 0x1.55554f1feea8bp-5, 0x1.1113e167e9035p-7, 0x1.6b2b7a3b88cbep-10, 0x1.c0f3b5f339ef9p-13,
          0x1.55554fd80f16cp-5, 0x1.110e9127c54fdp-7, 0x1.6b43875a2b4d7p-10, 0x1.81dc30fb86c5bp-13 },
        { 0x1.55553c0f39985p-5, 0x1.11192673b4f18p-7, 0x1.6a39726db87fap-10, 0x1.cf20511ee5ef4p-13,
          0x1.55554047eccdfp-5, 0x1.110a44f8de8a4p-7, 0x1.6a7e569f5502dp-10, 0x1.76529a8bee3e4p-13 },
        { 0x1.5555076ed1d57p-5, 0x1.1123f40428045p-7, 0x1.68c9b57c2529ep-10, 0x1.df0e41be7d283p-13,
          0x1.55551878ed7cdp-5, 0x1.1102191653297p-7, 0x1.69683c472de25p-10, 0x1.6a478f77c2fd7p-13 },
        { 0x1.555489a7c024ap-5, 0x1.113820a535784p-7, 0x1.66b1afbbc5ae0p-10, 0x1.f128aaa9180aap-13,
          0x1.5554c0da75a9ap-5, 0x1.10f408732a5a4p-7, 0x1.67f254c7210e2p-10, 0x1.5da5974813d72p-13 },
        { 0x1.55537429b8cf2p-5, 0x1.115c0363cb29ep-7, 0x1.63b1793a22f5ap-10, 0x1.03062922195e3p-12,
          0x1.5554107ab239ep-5, 0x1.10dd2e456f538p-7, 0x1.66085cf0ecb2fp-10, 0x1.504e594d0b347p-13 },
        { 0x1.5551157670a8bp-5, 0x1.119c5768dfc74p-7, 0x1.5f48b87ebf4c2p-10, 0x1.0f9991f817fbbp-12,
          0x1.5552bf9649b33p-5, 0x1.10b93bf8eef9cp-7, 0x1.638dfd044ef46p-10, 0x1.42188cd080cc0p-13 },
    };
#elif DSPARK_EDGES == 4
    static constexpr int cornerBands = 32;
    static constexpr int cornerTerms = 4;
    static constexpr Phase corner[cornerBands][2 * cornerTerms] = {
        { 0x1.5555555551967p-5, 0x1.1111113539eb2p-7, 0x1.6c15e88fb8e4ap-10, 0x1.a21a2c80ba015p-13,
          0x1.5555555551965p-5, 0x1.111110ed01b9cp-7, 0x1.6c15e97d15fe5p-10, 0x1.9e1c0193a7cadp-13 },
        { 0x1.55555554a3556p-5, 0x1.1111133d5c71fp-7, 0x1.6c11e02f9ef86p-10, 0x1.a4c96f30dafe3p-13,
          0x1.55555554a614fp-5, 0x1.11110eed62f45p-7, 0x1.6c11f27ee3d2dp-10, 0x1.9b78886aebf1ap-13 },
        { 0x1.55555550ee085p-5, 0x1.111119ac16860p-7, 0x1.6c0a9a7bae1b2p-10, 0x1.a77b5b796bae8p-13,
          0x1.555555510d6abp-5, 0x1.111108b132303p-7, 0x1.6c0ae6d4d6a18p-10, 0x1.98dc6b1ae9827p-13 },
        { 0x1.55555545d249ep-5, 0x1.1111272829619p-7, 0x1.6bfffd89b3b3cp-10, 0x1.aa349db320b51p-13,
          0x1.55555546708eap-5, 0x1.1110fbd06650fp-7, 0x1.6c00c51a1acd0p-10, 0x1.964308e69284fp-13 },
        { 0x1.5555552c91e8cp-5, 0x1.11113ea8d08a7p-7, 0x1.6bf1d61b1e92cp-10, 0x1.acfab9ac9422cp-13,
          0x1.5555552eabaeap-5, 0x1.1110e5b2986a3p-7, 0x1.6bf37475283b2p-10, 0x1.93a73d9e2a0b6p-13 },
        { 0x1.555554fbe7e10p-5, 0x1.111163537583cp-7, 0x1.6bdffb3537f85p-10, 0x1.afce2b18f042cp-13,
          0x1.555555018d48ep-5, 0x1.1110c3b5840ccp-7, 0x1.6be2e86b0aa21p-10, 0x1.9108f989845a8p-13 },
        { 0x1.555554a6e8263p-5, 0x1.111198f79c433p-7, 0x1.6bca1e8392199p-10, 0x1.b2b301769e745p-13,
          0x1.555554b3f1a62p-5, 0x1.111092bca50e8p-7, 0x1.6bcef3abe567dp-10, 0x1.8e64dbcaeae22p-13 },
        { 0x1.5555541cd8e7fp-5, 0x1.1111e3bb53227p-7, 0x1.6baffbc84fa97p-10, 0x1.b5aa505bd2ab0p-13,
          0x1.55555437d69acp-5, 0x1.11104f87598c8p-7, 0x1.6bb77593cc470p-10, 0x1.8bba6bba8c739p-13 },
        { 0x1.5555534865b5bp-5, 0x1.111248421a5bfp-7, 0x1.6b914996c9813p-10, 0x1.b8b513f197361p-13,
          0x1.5555537bdd6fep-5, 0x1.110ff693176c2p-7, 0x1.6b9c4bdc36d11p-10, 0x1.89095220682a5p-13 },
        { 0x1.5555520ed10f6p-5, 0x1.1112cbbbeda76p-7, 0x1.6b6db8c3c2c03p-10, 0x1.bbd44582ecf60p-13,
          0x1.5555526ada9a9p-5, 0x1.110f841592d77p-7, 0x1.6b7d526c672dfp-10, 0x1.865145b9d9dbfp-13 },
        { 0x1.5555504f035b3p-5, 0x1.111373f64b99cp-7, 0x1.6b44f3d0014c7p-10, 0x1.bf08e4b10cf84p-13,
          0x1.555550eb56c8dp-5, 0x1.110ef3f649b1fp-7, 0x1.6b5a632fb1adep-10, 0x1.839203136b560p-13 },
        { 0x1.55554de07120bp-5, 0x1.1114476f8976dp-7, 0x1.6b169e45a498dp-10, 0x1.c253fc77fa085p-13,
          0x1.55554edeff2abp-5, 0x1.110e41c75ff55p-7, 0x1.6b3355ebe65c0p-10, 0x1.80cb48a597451p-13 },
        { 0x1.55554a91d1422p-5, 0x1.11154d6ccced4p-7, 0x1.6ae2540445256p-10, 0x1.c5b6a67ab57b2p-13,
          0x1.55554c2202880p-5, 0x1.110d68bdb6894p-7, 0x1.6b0800158d4acp-10, 0x1.7dfcd4c14dd7bp-13 },
        { 0x1.555546279a7d4p-5, 0x1.11168e13163f9p-7, 0x1.6aa7a87847b49p-10, 0x1.c9320d9985c16p-13,
          0x1.5555488a584b4p-5, 0x1.110c63a822631p-7, 0x1.6ad834a09d3e8p-10, 0x1.7b266451f24d0p-13 },
        { 0x1.5555405a3dc1dp-5, 0x1.11181283d7944p-7, 0x1.6a6625b9fd276p-10, 0x1.ccc7704427f5ap-13,
          0x1.555543e6ee33dp-5, 0x1.110b2ce5a771fp-7, 0x1.6aa3c3cd056fap-10, 0x1.7847b20b68ee7p-13 },
        { 0x1.555538d410dc0p-5, 0x1.1119e4fdaa420p-7, 0x1.6a1d4b9126fd7p-10, 0x1.d07822bdb879cp-13,
          0x1.55553dfeb8cfdp-5, 0x1.1109be5a94e23p-7, 0x1.6a6a7aee2afc9p-10, 0x1.756075cdd8376p-13 },
        { 0x1.55552f2eda4c6p-5, 0x1.111c1101d27cep-7, 0x1.69cc8e582e50ep-10, 0x1.d4459179f1bb5p-13,
          0x1.5555368fa23eap-5, 0x1.110811645e19bp-7, 0x1.6a2c242cf595cp-10, 0x1.7270642886a27p-13 },
        { 0x1.555522f0ec15fp-5, 0x1.111ea37f5ce44p-7, 0x1.697355ba937aap-10, 0x1.d83143a3dee50p-13,
          0x1.55552d4d51d49p-5, 0x1.11061ecbfed3ep-7, 0x1.69e88642f655ep-10, 0x1.6f772de4ef37cp-13 },
        { 0x1.55551389b758fp-5, 0x1.1121ab04ccdc1p-7, 0x1.6910fb489ae67p-10, 0x1.dc3cdde27cab3p-13,
          0x1.555521dfc66ccp-5, 0x1.1103deb6bb0f5p-7, 0x1.699f642e8bb09p-10, 0x1.6c747f9adb5c9p-13 },
        { 0x1.5555004dbdcc9p-5, 0x1.112537f980ebdp-7, 0x1.68a4c8d980d69p-10, 0x1.e06a2569ddf8bp-13,
          0x1.555513e1bbf3bp-5, 0x1.11014894fb666p-7, 0x1.69507cde9ea85p-10, 0x1.69680142b8b2ap-13 },
        { 0x1.5554e871c038ep-5, 0x1.11295ce02c6a5p-7, 0x1.682df6b447b4fp-10, 0x1.e4bb0367a0425p-13,
          0x1.555502ded3597p-5, 0x1.10fe530efe7f6p-7, 0x1.68fb8ad4db63dp-10, 0x1.665155c2eae68p-13 },
        { 0x1.5554cb0501980p-5, 0x1.112e2ea410ee7p-7, 0x1.67aba97553db3p-10, 0x1.e93188de1d9c4p-13,
          0x1.5554ee517271bp-5, 0x1.10faf3ef0c016p-7, 0x1.68a043bd13877p-10, 0x1.63301a752482ep-13 },
        { 0x1.5554a6eaaf466p-5, 0x1.1133c4e94498ep-7, 0x1.671cf08faa7dap-10, 0x1.edcfebe2f730bp-13,
          0x1.5554d5a07f39bp-5, 0x1.10f7200fd8618p-7, 0x1.683e58a32cadap-10, 0x1.6003ebd4b02bfp-13 },
        { 0x1.55547ad76179fp-5, 0x1.113a39ad0e8e8p-7, 0x1.6680d538dd83dp-10, 0x1.f2980c1581052p-13,
          0x1.5554b820b1eb8p-5, 0x1.10f2cbd371e1fp-7, 0x1.67d58268392c1p-10, 0x1.5cccc3436386fp-13 },
        { 0x1.55544540abbd6p-5, 0x1.1141aad5e582ep-7, 0x1.65d63aff6c7e5p-10, 0x1.f78c605501e75p-13,
          0x1.5554950bf94e4p-5, 0x1.10edea282892bp-7, 0x1.67656b150cb74p-10, 0x1.598a4226a9701p-13 },
        { 0x1.5554044c58806p-5, 0x1.114a3b541029ep-7, 0x1.651bd2b28f704p-10, 0x1.fcb025588c396p-13,
          0x1.55546b7887ee3p-5, 0x1.10e86bce2ac3bp-7, 0x1.66eda308f1547p-10, 0x1.563b80589bfa8p-13 },
        { 0x1.5553b5c4604c0p-5, 0x1.115413550c46ap-7, 0x1.645023c6411ebp-10, 0x1.0103770182f4fp-12,
          0x1.55543a5c0fed1p-5, 0x1.10e2404dbf9afp-7, 0x1.666dbac888493p-10, 0x1.52dfd28502c3ep-13 },
        { 0x1.5553570d4ebbep-5, 0x1.115f60155b1dap-7, 0x1.63719ae043fcep-10, 0x1.03ca188347523p-12,
          0x1.55540086692f8p-5, 0x1.10db55b51c50ap-7, 0x1.65e53f16a7bdbp-10, 0x1.4f76a776cc9d6p-13 },
        { 0x1.5552e4d33d7d4p-5, 0x1.116c5bcfb5cc5p-7, 0x1.627e010f42613p-10, 0x1.06af389708074p-12,
          0x1.5553bc99dc0d0p-5, 0x1.10d3982b05504p-7, 0x1.6553b329111bcp-10, 0x1.4bff63587ddebp-13 },
        { 0x1.555259f30ff51p-5, 0x1.117b682c903d5p-7, 0x1.6170d57d3f465p-10, 0x1.09bbedab93c00p-12,
          0x1.55536d03d1eebp-5, 0x1.10caf1aee8ffap-7, 0x1.64b88f92d7721p-10, 0x1.48795e9351e08p-13 },
        { 0x1.5551b53823bd7p-5, 0x1.118c708806edbp-7, 0x1.604e1e14e359ep-10, 0x1.0ce085faa766cp-12,
          0x1.55530ff42c1ddp-5, 0x1.10c149ceb1df0p-7, 0x1.64134106c33aep-10, 0x1.44e3e48a3caa4p-13 },
        { 0x1.5550efbdc3b51p-5, 0x1.119ff18f282dap-7, 0x1.5f10214bc9b0cp-10, 0x1.10292d71dbbc0p-12,
          0x1.5552a352f6872p-5, 0x1.10b68550555d2p-7, 0x1.636326eac5832p-10, 0x1.413e322b3fcfcp-13 },
    };
#elif DSPARK_EDGES == 5
    static constexpr int cornerBands = 8;
    static constexpr int cornerTerms = 5;
    static constexpr Phase corner[cornerBands][2 * cornerTerms] = {
        { 0x1.55555a976966ep-5, 0x1.11094c4d7d17ep-7, 0x1.729605df84a67p-10, 0x0.0p+0, 0x0.0p+0,
          0x1.555550156a2e9p-5, 0x1.11096582d3d0ap-7, 0x1.65b08852f2aa6p-10, 0x0.0p+0, 0x0.0p+0 },
        { 0x1.5555af6ec03b8p-5, 0x1.10e1fa9960e23p-7, 0x1.7bac5a0920a7bp-10, 0x0.0p+0, 0x0.0p+0,
          0x1.55550052792a6p-5, 0x1.10e48d3baa201p-7, 0x1.5d31c06eb69e7p-10, 0x0.0p+0, 0x0.0p+0 },
        { 0x1.55554f1feea8bp-5, 0x1.1113e167e9035p-7, 0x1.6b2b7a3b88cbep-10, 0x1.c0f3b5f339ef9p-13, 0x0.0p+0,
          0x1.55554fd80f16cp-5, 0x1.110e9127c54fdp-7, 0x1.6b43875a2b4d7p-10, 0x1.81dc30fb86c5bp-13, 0x0.0p+0 },
        { 0x1.55553c0f39985p-5, 0x1.11192673b4f18p-7, 0x1.6a39726db87fap-10, 0x1.cf20511ee5ef4p-13, 0x0.0p+0,
          0x1.55554047eccdfp-5, 0x1.110a44f8de8a4p-7, 0x1.6a7e569f5502dp-10, 0x1.76529a8bee3e4p-13, 0x0.0p+0 },
        { 0x1.5555076ed1d57p-5, 0x1.1123f40428045p-7, 0x1.68c9b57c2529ep-10, 0x1.df0e41be7d283p-13, 0x0.0p+0,
          0x1.55551878ed7cdp-5, 0x1.1102191653297p-7, 0x1.69683c472de25p-10, 0x1.6a478f77c2fd7p-13, 0x0.0p+0 },
        { 0x1.555489a7c024ap-5, 0x1.113820a535784p-7, 0x1.66b1afbbc5ae0p-10, 0x1.f128aaa9180aap-13, 0x0.0p+0,
          0x1.5554c0da75a9ap-5, 0x1.10f408732a5a4p-7, 0x1.67f254c7210e2p-10, 0x1.5da5974813d72p-13, 0x0.0p+0 },
        { 0x1.55537429b8cf2p-5, 0x1.115c0363cb29ep-7, 0x1.63b1793a22f5ap-10, 0x1.03062922195e3p-12, 0x0.0p+0,
          0x1.5554107ab239ep-5, 0x1.10dd2e456f538p-7, 0x1.66085cf0ecb2fp-10, 0x1.504e594d0b347p-13, 0x0.0p+0 },
        { 0x1.555583e84d9fcp-5, 0x1.1108f52b2c259p-7, 0x1.6d2b3bbbd0dc0p-10, 0x1.8e77c23bb24dap-13, 0x1.1448aad957928p-15,
          0x1.55553a1978442p-5, 0x1.110c3357d9e45p-7, 0x1.6b6acddd94fc1p-10, 0x1.9480ef1c8f9e4p-13, 0x1.3c3952bc07c4dp-16 },
    };
#else
  #error "Unknown edge approximation"
#endif
    template <bool After>
    [[nodiscard]] static DSPARK_OSC_INLINE Phase phi4(Phase x, Phase x2, Phase inc) noexcept
    {
        const int row = std::min(static_cast<int>(inc * (2 * cornerBands)), cornerBands - 1);
        const Phase* c = corner[row] + (After ? 0 : cornerTerms);
        const Phase low = c[0] + x * c[1];
#if DSPARK_EDGES == 5
        if (row < 2) return low + x2 * c[2];
        if (row != 7) return low + x2 * (c[2] + x * c[3]);
#endif
        if constexpr (cornerTerms == 4) return low + x2 * (c[2] + x * c[3]);
        else return low + x2 * (c[2] + x * c[3] + x2 * c[4]);
    }
#endif
};
