// Trilith: in-process Metal AIR (.metallib) -> Vulkan 1.3 SPIR-V compiler for Android & macOS.
// The whole pipeline runs in memory, with no external tools:
//   MTLB bitcode -> air2spv -> LLVM SPIR-V backend (-O2 -disable-lsr, with lower-switch & structurizecfg
//   fallbacks) -> merge fix -> spirv-opt -Os -> compute workgroup spec -> signed texel offsets -> spirv-val.
//
// Copyright (C) 2026 the Trilith contributors.
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "air2spv.cpp"
#include "air2spv_lib.h"

#include "llvm-c/Target.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include "spirv-tools/libspirv.hpp"
#include "spirv-tools/optimizer.hpp"

#include <cstdio>
#include <cstring>
#include <mutex>

namespace {

std::once_flag g_init_once;
std::mutex g_compile_mutex;

void initSpirvBackendOnce() {
    LLVMInitializeSPIRVTargetInfo();
    LLVMInitializeSPIRVTarget();
    LLVMInitializeSPIRVTargetMC();
    LLVMInitializeSPIRVAsmPrinter();
    const char *argv[] = {"trilith-air2spv", "-disable-lsr", nullptr};
    cl::ParseCommandLineOptions(2, argv, "", &nulls());
}

using SpvInst = std::vector<uint32_t>;

bool splitSpirv(const std::vector<uint32_t> &w, uint32_t head[5], std::vector<SpvInst> &ins) {
    if (w.size() < 5 || w[0] != 0x07230203u) return false;
    for (int i = 0; i < 5; i++) head[i] = w[i];
    ins.clear();
    size_t i = 5;
    while (i < w.size()) {
        uint32_t len = w[i] >> 16;
        if (len == 0 || i + len > w.size()) return false;
        ins.emplace_back(w.begin() + i, w.begin() + i + len);
        i += len;
    }
    return true;
}

void flattenSpirv(const uint32_t head[5], const std::vector<SpvInst> &ins, std::vector<uint32_t> &out) {
    size_t total = 5;
    for (const auto &x : ins) total += x.size();
    out.clear();
    out.reserve(total);
    for (int i = 0; i < 5; i++) out.push_back(head[i]);
    for (const auto &x : ins) out.insert(out.end(), x.begin(), x.end());
}

bool isSpirvTerminator(uint32_t op) {
    return (op >= 249 && op <= 255) || op == 4416;
}

// Reorders SPIR-V merge instructions before control-flow merge targets.
bool fixSpirvMerges(std::vector<uint32_t> &w) {
    uint32_t head[5];
    std::vector<SpvInst> ins;
    if (!splitSpirv(w, head, ins)) return false;
    std::vector<SpvInst> out;
    out.reserve(ins.size());
    size_t k = 0;
    while (k < ins.size()) {
        uint32_t op = ins[k][0] & 0xffffu;
        if ((op == 246 || op == 247) && k + 1 < ins.size() && !isSpirvTerminator(ins[k + 1][0] & 0xffffu)) {
            SpvInst merge = ins[k];
            size_t j = k + 1;
            while (j < ins.size() && !isSpirvTerminator(ins[j][0] & 0xffffu)) {
                out.push_back(ins[j]);
                j++;
            }
            out.push_back(std::move(merge));
            k = j;
            continue;
        }
        out.push_back(std::move(ins[k]));
        k++;
    }
    flattenSpirv(head, out, w);
    return true;
}

// Port of gpu/spv_workgroup_spec.py
bool applyWorkgroupSpec(std::vector<uint32_t> &w) {
    uint32_t head[5];
    std::vector<SpvInst> ins;
    if (!splitSpirv(w, head, ins)) return false;
    constexpr uint32_t OP_EXECUTION_MODE = 16, OP_EXECUTION_MODE_ID = 331, OP_DECORATE = 71;
    constexpr uint32_t OP_TYPE_INT = 21, OP_SPEC_CONSTANT = 50, OP_FUNCTION = 54;
    constexpr uint32_t LOCAL_SIZE = 17, LOCAL_SIZE_ID = 38, SPEC_ID = 1;

    size_t k = ins.size();
    for (size_t j = 0; j < ins.size(); j++) {
        if ((ins[j][0] & 0xffffu) == OP_EXECUTION_MODE && ins[j].size() >= 6 && ins[j][2] == LOCAL_SIZE) {
            k = j;
            break;
        }
    }
    if (k == ins.size()) return true;

    uint32_t bound = head[3];
    uint32_t entry = ins[k][1];
    uint32_t sizes[3] = {ins[k][3], ins[k][4], ins[k][5]};
    uint32_t uintTy = 0;
    for (const auto &x : ins) {
        if ((x[0] & 0xffffu) == OP_TYPE_INT && x.size() >= 4 && x[2] == 32 && x[3] == 0) {
            uintTy = x[1];
            break;
        }
    }
    std::vector<SpvInst> newTypes;
    if (!uintTy) {
        uintTy = bound++;
        newTypes.push_back({(4u << 16) | OP_TYPE_INT, uintTy, 32, 0});
    }
    uint32_t ids[3] = {bound, bound + 1, bound + 2};
    bound += 3;
    ins[k] = {(6u << 16) | OP_EXECUTION_MODE_ID, entry, LOCAL_SIZE_ID, ids[0], ids[1], ids[2]};

    std::vector<SpvInst> decs, consts;
    for (uint32_t a = 0; a < 3; a++) {
        decs.push_back({(4u << 16) | OP_DECORATE, ids[a], SPEC_ID, 3000u + a});
        consts.push_back({(4u << 16) | OP_SPEC_CONSTANT, uintTy, ids[a], sizes[a]});
    }

    size_t firstType = ins.size();
    for (size_t j = 0; j < ins.size(); j++) {
        uint32_t op = ins[j][0] & 0xffffu;
        if (op >= 19 && op <= 39) { firstType = j; break; }
    }
    if (firstType == ins.size()) return false;
    decs.insert(decs.end(), newTypes.begin(), newTypes.end());
    ins.insert(ins.begin() + firstType, decs.begin(), decs.end());

    size_t firstFn = ins.size();
    for (size_t j = 0; j < ins.size(); j++) {
        if ((ins[j][0] & 0xffffu) == OP_FUNCTION) { firstFn = j; break; }
    }
    if (firstFn == ins.size()) return false;
    ins.insert(ins.begin() + firstFn, consts.begin(), consts.end());

    head[3] = bound;
    flattenSpirv(head, ins, w);
    return true;
}

int imageMaskPos(uint32_t op) {
    switch (op) {
    case 87: case 88: case 91: case 92: case 95: case 98: return 5;
    case 89: case 90: case 93: case 94: case 96: case 97: case 99: return 6;
    default: return -1;
    }
}

// Port of gpu/spv_signed_offsets.py
bool applySignedOffsets(std::vector<uint32_t> &w) {
    uint32_t head[5];
    std::vector<SpvInst> ins;
    if (!splitSpirv(w, head, ins)) return false;
    constexpr uint32_t OP_TYPE_INT = 21, OP_TYPE_VECTOR = 23, OP_CONSTANT = 43, OP_CONSTANT_COMPOSITE = 44, OP_FUNCTION = 54;

    uint32_t bound = head[3];
    std::map<uint32_t, SpvInst> types, consts;
    for (const auto &x : ins) {
        uint32_t op = x[0] & 0xffffu;
        if ((op == OP_TYPE_INT || op == OP_TYPE_VECTOR) && x.size() >= 2) types[x[1]] = x;
        if ((op == OP_CONSTANT || op == OP_CONSTANT_COMPOSITE) && x.size() >= 3) consts[x[2]] = x;
    }

    auto isUnsignedInt = [&](uint32_t t) -> bool {
        auto it = types.find(t);
        return it != types.end() && (it->second[0] & 0xffffu) == OP_TYPE_INT && it->second.size() >= 4 && it->second[3] == 0;
    };

    std::vector<SpvInst> newGlobals;
    std::map<uint32_t, uint32_t> made, signedVec;
    uint32_t signedInt = 0;

    std::function<uint32_t(uint32_t)> signedConst = [&](uint32_t cid) -> uint32_t {
        if (auto it = made.find(cid); it != made.end()) return it->second;
        auto cit = consts.find(cid);
        if (cit == consts.end()) return 0;
        const SpvInst &c = cit->second;
        uint32_t op = c[0] & 0xffffu, ty = c[1];
        if (!signedInt) {
            for (const auto &[tid, tx] : types)
                if ((tx[0] & 0xffffu) == OP_TYPE_INT && tx.size() >= 4 && tx[2] == 32 && tx[3] == 1) { signedInt = tid; break; }
            if (!signedInt) {
                signedInt = bound++;
                newGlobals.push_back({(4u << 16) | OP_TYPE_INT, signedInt, 32, 1});
            }
        }
        uint32_t r = 0;
        if (op == OP_CONSTANT && isUnsignedInt(ty) && types[ty][2] == 32 && c.size() >= 4) {
            r = bound++;
            newGlobals.push_back({(4u << 16) | OP_CONSTANT, signedInt, r, c[3]});
        } else if (op == OP_CONSTANT_COMPOSITE && types.count(ty) && (types[ty][0] & 0xffffu) == OP_TYPE_VECTOR &&
                   types[ty].size() >= 4 && isUnsignedInt(types[ty][2])) {
            uint32_t n = types[ty][3];
            if (!signedVec.count(n)) {
                uint32_t vt = 0;
                for (const auto &[tid, tx] : types)
                    if ((tx[0] & 0xffffu) == OP_TYPE_VECTOR && tx.size() >= 4 && tx[2] == signedInt && tx[3] == n) { vt = tid; break; }
                if (!vt) {
                    vt = bound++;
                    newGlobals.push_back({(4u << 16) | OP_TYPE_VECTOR, vt, signedInt, n});
                }
                signedVec[n] = vt;
            }
            SpvInst comp = {((uint32_t)c.size() << 16) | OP_CONSTANT_COMPOSITE, signedVec[n], 0};
            for (size_t p = 3; p < c.size(); p++) {
                uint32_t sc = signedConst(c[p]);
                if (!sc) return 0;
                comp.push_back(sc);
            }
            r = bound++;
            comp[2] = r;
            newGlobals.push_back(std::move(comp));
        } else {
            return 0;
        }
        made[cid] = r;
        return r;
    };

    for (auto &x : ins) {
        int mp = imageMaskPos(x[0] & 0xffffu);
        if (mp < 0 || (int)x.size() <= mp) continue;
        uint32_t mask = x[mp];
        size_t at = (size_t)mp + 1;
        const struct { uint32_t bit, words; } ops[] = {{0x1, 1}, {0x2, 1}, {0x4, 2}, {0x8, 1}, {0x10, 1}};
        for (auto o : ops) {
            if (!(mask & o.bit)) continue;
            if (o.bit == 0x8 && at < x.size()) {
                if (uint32_t s = signedConst(x[at])) x[at] = s;
            }
            at += o.words;
        }
    }

    if (!newGlobals.empty()) {
        size_t firstFn = ins.size();
        for (size_t j = 0; j < ins.size(); j++)
            if ((ins[j][0] & 0xffffu) == OP_FUNCTION) { firstFn = j; break; }
        if (firstFn == ins.size()) return false;
        ins.insert(ins.begin() + firstFn, newGlobals.begin(), newGlobals.end());
    }
    head[3] = bound;
    flattenSpirv(head, ins, w);
    return true;
}

/* The SPIR-V backend of the LLVM in the build bundle turns Metal's a * b + c into GLSL.std.450 Fma by the thousand
   (CoreAnimation's uber shader: 1291, many on half vectors, against 20 from the LLVM before it), and Adreno's
   compiler fails such a pipeline: the backdrop fill and its gamma were never drawn. Each Fma becomes an FMul and an
   FAdd again, as before. */
bool splitFma(std::vector<uint32_t> &w) {
    uint32_t head[5];
    std::vector<SpvInst> ins;
    if (!splitSpirv(w, head, ins)) return false;
    constexpr uint32_t OP_EXT_INST_IMPORT = 11, OP_EXT_INST = 12, OP_FADD = 129, OP_FMUL = 133, GLSL_FMA = 50;
    uint32_t glsl = 0;
    for (const SpvInst &x : ins)
        if ((x[0] & 0xffffu) == OP_EXT_INST_IMPORT && x.size() >= 3 &&
            !strncmp(reinterpret_cast<const char *>(&x[2]), "GLSL.std.450", (x.size() - 2) * 4)) glsl = x[1];
    if (!glsl) return true;
    std::vector<SpvInst> out;
    out.reserve(ins.size());
    bool changed = false;
    for (SpvInst &x : ins) {
        if ((x[0] & 0xffffu) == OP_EXT_INST && x.size() == 8 && x[3] == glsl && x[4] == GLSL_FMA) {
            uint32_t type = x[1], result = x[2], product = head[3]++;
            out.push_back({(5u << 16) | OP_FMUL, type, product, x[5], x[6]});
            out.push_back({(5u << 16) | OP_FADD, type, result, product, x[7]});
            changed = true;
            continue;
        }
        out.push_back(std::move(x));
    }
    if (changed) flattenSpirv(head, out, w);
    return true;
}

/* Fragment shaders writing BuiltIn FragDepth (22) require OpExecutionMode DepthReplacing (12). */
bool ensureFragDepthMode(std::vector<uint32_t> &w) {
    uint32_t head[5];
    std::vector<SpvInst> ins;
    if (!splitSpirv(w, head, ins)) return false;
    constexpr uint32_t OP_ENTRY_POINT = 15, OP_EXECUTION_MODE = 16, OP_DECORATE = 71;
    constexpr uint32_t EXEC_FRAGMENT = 4, MODE_DEPTH_REPLACING = 12, DEC_BUILTIN = 11, BI_FRAG_DEPTH = 22;

    bool hasFragDepth = false;
    for (const auto &x : ins) {
        if ((x[0] & 0xffffu) == OP_DECORATE && x.size() >= 4 && x[2] == DEC_BUILTIN && x[3] == BI_FRAG_DEPTH) {
            hasFragDepth = true;
            break;
        }
    }
    if (!hasFragDepth) return true;

    uint32_t entry = 0;
    size_t lastEp = ins.size();
    for (size_t j = 0; j < ins.size(); j++) {
        if ((ins[j][0] & 0xffffu) == OP_ENTRY_POINT && ins[j].size() >= 4) {
            lastEp = j;
            if (ins[j][1] == EXEC_FRAGMENT) entry = ins[j][2];
        }
    }
    if (!entry || lastEp == ins.size()) return true;
    for (const auto &x : ins) {
        if ((x[0] & 0xffffu) == OP_EXECUTION_MODE && x.size() >= 3 && x[1] == entry && x[2] == MODE_DEPTH_REPLACING)
            return true;
    }
    ins.insert(ins.begin() + lastEp + 1, {(3u << 16) | OP_EXECUTION_MODE, entry, MODE_DEPTH_REPLACING});
    flattenSpirv(head, ins, w);
    return true;
}

/* What the LLVM in the build bundle writes and Adreno's compiler fails a pipeline on (CoreAnimation's uber shader:
   the backdrop fill and its gamma were never drawn), which the SPIRV-Tools in the bundle does not fold:
   "not c" as OpLogicalNotEqual c, true (176 of them) becomes OpLogicalNot c, and the structurizer's
   "x = select c, 0, 1; b = (0 == x)" before nearly every branch (850) becomes "b = c || c". */
bool foldBoolSelects(std::vector<uint32_t> &w) {
    uint32_t head[5];
    std::vector<SpvInst> ins;
    if (!splitSpirv(w, head, ins)) return false;
    constexpr uint32_t OP_CONSTANT_TRUE = 41, OP_CONSTANT = 43, OP_LOGICAL_NOT_EQUAL = 165, OP_LOGICAL_OR = 166,
                       OP_LOGICAL_NOT = 168, OP_SELECT = 169, OP_IEQUAL = 170;
    std::vector<uint32_t> zero(head[3], 0), one(head[3], 0), selCond(head[3], 0), truth(head[3], 0);
    for (const SpvInst &x : ins) {
        uint32_t op = x[0] & 0xffffu;
        if (op == OP_CONSTANT && x.size() == 4 && x[2] < head[3]) zero[x[2]] = x[3] == 0, one[x[2]] = x[3] == 1;
        if (op == OP_CONSTANT_TRUE && x.size() == 3 && x[2] < head[3]) truth[x[2]] = 1;
    }
    for (const SpvInst &x : ins)
        if ((x[0] & 0xffffu) == OP_SELECT && x.size() == 6 && x[2] < head[3] && x[4] < head[3] && x[5] < head[3] && zero[x[4]] && one[x[5]])
            selCond[x[2]] = x[3];
    bool changed = false;
    for (SpvInst &x : ins) {
        if ((x[0] & 0xffffu) == OP_LOGICAL_NOT_EQUAL && x.size() == 5 && x[3] < head[3] && x[4] < head[3] && (truth[x[3]] || truth[x[4]])) {
            x = {(4u << 16) | OP_LOGICAL_NOT, x[1], x[2], truth[x[4]] ? x[3] : x[4]};
            changed = true;
            continue;
        }
        if ((x[0] & 0xffffu) != OP_IEQUAL || x.size() != 5 || x[3] >= head[3] || x[4] >= head[3]) continue;
        uint32_t cond = zero[x[3]] ? selCond[x[4]] : zero[x[4]] ? selCond[x[3]] : 0;
        if (!cond) continue;
        x = {(5u << 16) | OP_LOGICAL_OR, x[1], x[2], cond, cond};
        changed = true;
    }
    if (changed) flattenSpirv(head, ins, w);
    return true;
}

bool emitSpirvWords(Module &mod, std::vector<uint32_t> &outWords, std::string &errOut) {
    std::string lookupErr;
    Triple triple = mod.getTargetTriple();
    const Target *target = TargetRegistry::lookupTarget(triple, lookupErr);
    if (!target) {
        errOut = "SPIRV target lookup failed: " + lookupErr;
        return false;
    }
    TargetOptions opt;
    std::unique_ptr<TargetMachine> tm(
        target->createTargetMachine(triple, "", "", opt, std::nullopt, std::nullopt, CodeGenOptLevel::Default));
    if (!tm) {
        errOut = "createTargetMachine failed";
        return false;
    }
    mod.setDataLayout(tm->createDataLayout());
    SmallVector<char, 0> bytes;
    raw_svector_ostream os(bytes);
    legacy::PassManager pm;
    if (tm->addPassesToEmitFile(pm, os, nullptr, CodeGenFileType::ObjectFile)) {
        errOut = "SPIRV backend cannot emit ObjectFile";
        return false;
    }
    pm.run(mod);
    if (bytes.empty() || (bytes.size() % 4) != 0) {
        errOut = "empty or unaligned SPIR-V output";
        return false;
    }
    outWords.resize(bytes.size() / 4);
    memcpy(outWords.data(), bytes.data(), bytes.size());
    return outWords.size() >= 5 && outWords[0] == 0x07230203u;
}

bool runFunctionPassPipeline(Module &mod, const char *pipeline, std::string &errOut) {
    LoopAnalysisManager lam;
    FunctionAnalysisManager fam;
    CGSCCAnalysisManager cam;
    ModuleAnalysisManager mam;
    PassBuilder pb;
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cam, mam);
    ModulePassManager mpm;
    if (Error e = pb.parsePassPipeline(mpm, pipeline)) {
        errOut = toString(std::move(e));
        return false;
    }
    mpm.run(mod, mam);
    return true;
}

bool validateSpirv(const std::vector<uint32_t> &w, std::string &valErr) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    valErr.clear();
    tools.SetMessageConsumer([&](spv_message_level_t, const char *, const spv_position_t &, const char *msg) {
        if (valErr.empty() && msg) valErr = msg;
    });
    return tools.Validate(w.data(), w.size());
}

bool optimizeSpirvSize(std::vector<uint32_t> &w, std::string &optErr) {
    spvtools::Optimizer opt(SPV_ENV_VULKAN_1_3);
    optErr.clear();
    opt.SetMessageConsumer([&](spv_message_level_t, const char *, const spv_position_t &, const char *msg) {
        if (optErr.empty() && msg) optErr = msg;
    });
    /* the performance passes, not the size ones: with the LLVM in the build bundle the structurizer leaves a select
       and a compare before nearly every branch of CoreAnimation's uber shader (850 of them), which -Os keeps and
       Adreno's compiler then fails the pipeline on; -O folds them away */
    opt.RegisterPerformancePasses();
    std::vector<uint32_t> optimized;
    if (!opt.Run(w.data(), w.size(), &optimized)) return false;
    w = std::move(optimized);
    return true;
}

bool writeFileAtomic(const char *path, const void *data, size_t len) {
    std::string tmp = std::string(path) + ".tmp";
    FILE *f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = (len == 0 || fwrite(data, 1, len, f) == len);
    if (fclose(f) != 0) ok = false;
    if (!ok) {
        remove(tmp.c_str());
        return false;
    }
    if (rename(tmp.c_str(), path) != 0) {
        remove(tmp.c_str());
        return false;
    }
    return true;
}

void setErr(char *buf, size_t cap, const std::string &s) {
    if (!buf || !cap) return;
    snprintf(buf, cap, "%s", s.c_str());
}

} // namespace

extern "C" __attribute__((visibility("default")))
int trilith_air2spv_compile(const uint8_t *mtlb, size_t mtlb_len, const char *spv_path, const char *refl_path,
                            char *err_buf, size_t err_cap) {
    if (err_buf && err_cap) err_buf[0] = 0;
    if (!mtlb || mtlb_len < 0x58 || memcmp(mtlb, "MTLB", 4) != 0) {
        setErr(err_buf, err_cap, "not an MTLB library");
        return 1;
    }
    uint64_t bc_off = 0, bc_size = 0;
    memcpy(&bc_off, mtlb + 0x48, 8);
    memcpy(&bc_size, mtlb + 0x50, 8);
    if (!bc_size || bc_off > mtlb_len || bc_size > mtlb_len - bc_off) {
        setErr(err_buf, err_cap, "invalid MTLB bitcode slice");
        return 1;
    }

    std::call_once(g_init_once, initSpirvBackendOnce);
    std::lock_guard<std::mutex> lock(g_compile_mutex);

    LLVMContext ctx;
    MemoryBufferRef bcRef(StringRef(reinterpret_cast<const char *>(mtlb + bc_off), (size_t)bc_size), "mtlb");
    Expected<std::unique_ptr<Module>> parsed = parseBitcodeFile(bcRef, ctx);
    if (!parsed) {
        setErr(err_buf, err_cap, "bitcode parse: " + toString(parsed.takeError()));
        return 1;
    }
    std::unique_ptr<Module> baseMod = std::move(*parsed);
    if (!translateAirModule(baseMod.get(), ctx)) {
        setErr(err_buf, err_cap, problems.empty() ? "air2spv failed" : problems.front());
        return 1;
    }
    std::string reflCopy = reflection;

    std::vector<uint32_t> spv;
    std::string stageErr;
    std::unique_ptr<Module> try1 = CloneModule(*baseMod);
    bool emitted = emitSpirvWords(*try1, spv, stageErr);
    if (!emitted) {
        std::unique_ptr<Module> try2 = CloneModule(*baseMod);
        if (!runFunctionPassPipeline(*try2, "function(lower-switch)", stageErr) ||
            !emitSpirvWords(*try2, spv, stageErr)) {
            setErr(err_buf, err_cap, "SPIRV codegen: " + stageErr);
            return 1;
        }
    }

    std::string valErr;
    if (!validateSpirv(spv, valErr)) {
        // Fallback for unstructured CFG / large UberShaders (A2Xghfc): structurize, then try again.
        std::unique_ptr<Module> try3 = CloneModule(*baseMod);
        if (!runFunctionPassPipeline(*try3, "function(lower-switch,fix-irreducible,unify-loop-exits,structurizecfg)", stageErr) ||
            !emitSpirvWords(*try3, spv, stageErr) ||
            !fixSpirvMerges(spv) ||
            !optimizeSpirvSize(spv, stageErr) ||
            !validateSpirv(spv, valErr)) {
            setErr(err_buf, err_cap, "SPIRV structurize/validate: " + (valErr.empty() ? stageErr : valErr));
            return 1;
        }
    }

    if (!splitFma(spv) || !ensureFragDepthMode(spv) || !applyWorkgroupSpec(spv) || !applySignedOffsets(spv) || !validateSpirv(spv, valErr)) {
        setErr(err_buf, err_cap, "SPIRV post-pass validate: " + valErr);
        return 1;
    }
    /* every shader through spirv-opt -O last, whichever way it was made: the first try validates too now, and
       Adreno fails some of those pipelines until the structurizer's leftovers are folded */
    {
        std::vector<uint32_t> tidy = spv;
        std::string optErr;
        foldBoolSelects(tidy);
        bool optimized = optimizeSpirvSize(tidy, optErr);
        std::string tidyErr;
        if (optimized && validateSpirv(tidy, tidyErr)) spv = std::move(tidy);
        else
            reflCopy += "# spirv-opt -O not used: " + (optimized ? "invalid result: " + tidyErr : optErr.empty() ? std::string("failed") : optErr) + "\n";
    }

    if (spv_path && !writeFileAtomic(spv_path, spv.data(), spv.size() * sizeof(uint32_t))) {
        setErr(err_buf, err_cap, "failed writing spv file");
        return 1;
    }
    if (refl_path && !writeFileAtomic(refl_path, reflCopy.data(), reflCopy.size())) {
        setErr(err_buf, err_cap, "failed writing refl file");
        return 1;
    }
    return 0;
}
