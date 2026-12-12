// Trilith: converts Metal AIR bitcode into SPIR-V-compatible LLVM IR for Vulkan replay.
// Driven via libair2spv.so in air2spv_lib.cpp (inlines helpers, maps bindings/stage IO, emits reflection).
//
// Copyright (C) 2026 the Trilith contributors.
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "llvm/ADT/StringMap.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/IR/Dominators.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"

#include <map>
#include <set>
#include <string>
#include <vector>

using namespace llvm;

namespace {

enum class Stage { Vertex, Fragment, Kernel };

// SPIR-V numbers the backend reads from spirv.Decorations.
enum { DecBuiltIn = 11, DecNoPerspective = 13, DecFlat = 14, DecCentroid = 16, DecSample = 17, DecLocation = 30 };
enum { BIPosition = 0, BIPointSize = 1, BIPrimitiveId = 7, BILayer = 9, BIViewportIndex = 10, BIFragCoord = 15,
       BIPointCoord = 16, BIFrontFacing = 17, BISampleId = 18, BIFragDepth = 22, BINumWorkgroups = 24,
       BIWorkgroupSize = 25, BIWorkgroupId = 26, BILocalInvocationId = 27, BIGlobalInvocationId = 28,
       BILocalInvocationIndex = 29, BISubgroupSize = 36, BINumSubgroups = 38, BISubgroupId = 40,
       BISubgroupLocalInvocationId = 41, BIVertexIndex = 42, BIInstanceIndex = 43,
       BIBaseVertex = 4424, BIBaseInstance = 4425 };
// LLVM SPIR-V address spaces.
enum { ASInput = 7, ASOutput = 8, ASStorageBuffer = 11 };

std::vector<std::string> problems;
std::string reflection;

void problem(const Twine &t) { problems.push_back(t.str()); }

std::string mdString(const MDNode *n, unsigned i) {
    if (i < n->getNumOperands())
        if (auto *s = dyn_cast<MDString>(n->getOperand(i))) return s->getString().str();
    return "";
}

// The operand after a given key in an !air argument or output node: !{..., !"air.location_index", i32 3, ...}.
const Metadata *after(const MDNode *n, StringRef key) {
    for (unsigned i = 0; i + 1 < n->getNumOperands(); i++)
        if (auto *s = dyn_cast<MDString>(n->getOperand(i)))
            if (s->getString() == key) return n->getOperand(i + 1).get();
    return nullptr;
}
bool has(const MDNode *n, StringRef key) {
    for (const MDOperand &o : n->operands())
        if (auto *s = dyn_cast_or_null<MDString>(o.get()))
            if (s->getString() == key) return true;
    return false;
}
int64_t mdInt(const Metadata *m, int64_t def = -1) {
    if (auto *c = dyn_cast_or_null<ConstantAsMetadata>(m))
        if (auto *ci = dyn_cast<ConstantInt>(c->getValue())) return ci->getSExtValue();
    return def;
}

struct Translator {
    Module &M;
    LLVMContext &C;
    DataLayout AirDL; // the layout Metal compiled buffer structures with
    Stage stage = Stage::Fragment;
    Function *entry = nullptr, *main = nullptr;
    IRBuilder<> B;
    Type *I32, *I64, *F32, *F16, *PtrSB;

    struct Buffer {
        Value *handle;
        Type *handleTy;
        bool writable;
    };
    std::map<Value *, Value *> imageHandles, samplerHandles; // argument (or constant sampler) -> handle
    std::map<unsigned, Value *> unnormFlag;                // sampler binding -> SpecConstant != 0 flag
    std::map<Value *, Type *> imageTypes;
    std::map<Value *, bool> imageHalf;                        // a half texture: sampled as float, narrowed after
    std::map<Value *, Buffer *> bufferOf;                     // pointer value -> its buffer
    std::map<Value *, Value *> offsetOf;                      // pointer value -> byte offset (i32)
    std::vector<std::unique_ptr<Buffer>> buffers;
    std::unique_ptr<Buffer> offsets;
    std::map<std::string, int> varyingLocation;
    int nextConstSampler = 0;

    Translator(Module &m) : M(m), C(m.getContext()), AirDL(m.getDataLayout()), B(m.getContext()) {
        I32 = Type::getInt32Ty(C), I64 = Type::getInt64Ty(C), F32 = Type::getFloatTy(C), F16 = Type::getHalfTy(C);
        PtrSB = PointerType::get(C, ASStorageBuffer);
    }

    // Declarations of llvm.spv.* with the mangled names the backend expects
    std::string typeName(Type *t) {
        if (auto *te = dyn_cast<TargetExtType>(t)) {
            std::string s = "t" + te->getName().str();
            std::replace(s.begin(), s.end(), '.', '.');
            for (Type *p : te->type_params()) s += "_" + typeName(p).substr(0);
            for (unsigned i : te->int_params()) s += "_" + std::to_string(i);
            return s + "t";
        }
        if (auto *v = dyn_cast<FixedVectorType>(t)) return "v" + std::to_string(v->getNumElements()) + typeName(v->getElementType());
        if (auto *a = dyn_cast<ArrayType>(t)) return "a" + std::to_string(a->getNumElements()) + typeName(a->getElementType());
        if (t->isFloatTy()) return "f32";
        if (t->isHalfTy()) return "f16";
        if (t->isIntegerTy()) return "i" + std::to_string(t->getIntegerBitWidth());
        if (auto *p = dyn_cast<PointerType>(t)) return "p" + std::to_string(p->getAddressSpace());
        return "x";
    }
    FunctionCallee spv(StringRef base, Type *ret, ArrayRef<Type *> args, ArrayRef<Type *> mangle) {
        std::string name = ("llvm.spv." + base).str();
        for (Type *t : mangle) name += "." + typeName(t);
        return M.getOrInsertFunction(name, FunctionType::get(ret, args, false));
    }
    Value *intrinsic(Intrinsic::ID id, ArrayRef<Value *> args, Type *t) {
        Function *f = Intrinsic::getOrInsertDeclaration(&M, id, {t});
        return B.CreateCall(f, args);
    }

    // Interface variables
    GlobalVariable *interfaceVar(StringRef name, Type *t, unsigned as, ArrayRef<std::pair<int, int>> decorations) {
        if (GlobalVariable *existing = M.getGlobalVariable(name, true)) return existing;
        auto *g = new GlobalVariable(M, t, as == ASInput, GlobalValue::ExternalLinkage, nullptr, name, nullptr,
                                     GlobalValue::GeneralDynamicTLSModel, as, as == ASInput);
        g->setVisibility(GlobalValue::HiddenVisibility);
        std::vector<Metadata *> decs;
        for (auto [d, v] : decorations) {
            std::vector<Metadata *> one{ConstantAsMetadata::get(ConstantInt::get(I32, d))};
            if (v >= 0) one.push_back(ConstantAsMetadata::get(ConstantInt::get(I32, v)));
            decs.push_back(MDNode::get(C, one));
        }
        g->setMetadata("spirv.Decorations", MDNode::get(C, decs));
        return g;
    }
    // What crosses the interface: half (and vectors of half) as float, booleans as i32.
    Type *interfaceType(Type *t) {
        if (t->isHalfTy()) return F32;
        if (auto *v = dyn_cast<FixedVectorType>(t))
            if (v->getElementType()->isHalfTy()) return FixedVectorType::get(F32, v->getNumElements());
        if (t->isIntegerTy(1)) return I32;
        return t;
    }
    Value *fromInterface(Value *v, Type *want) {
        if (v->getType() == want) return v;
        if (want->getScalarType()->isHalfTy()) return B.CreateFPTrunc(v, want);
        if (want->isIntegerTy(1)) return B.CreateICmpNE(v, ConstantInt::get(v->getType(), 0));
        return B.CreateBitOrPointerCast(v, want);
    }
    Value *toInterface(Value *v) {
        Type *t = interfaceType(v->getType());
        if (t == v->getType()) return v;
        if (v->getType()->getScalarType()->isHalfTy()) return B.CreateFPExt(v, t);
        if (v->getType()->isIntegerTy(1)) return B.CreateZExt(v, t);
        return v;
    }
    std::vector<std::pair<int, int>> interpolation(const MDNode *n) {
        std::vector<std::pair<int, int>> d;
        if (has(n, "air.no_perspective")) d.push_back({DecNoPerspective, -1});
        if (has(n, "air.flat")) d.push_back({DecFlat, -1});
        if (has(n, "air.centroid")) d.push_back({DecCentroid, -1});
        if (has(n, "air.sample")) d.push_back({DecSample, -1});
        return d;
    }
    int locationFor(const std::string &name) {
        auto it = varyingLocation.find(name);
        if (it != varyingLocation.end()) return it->second;
        int l = (int)varyingLocation.size();
        varyingLocation[name] = l;
        return l;
    }

    GlobalVariable *fragCoordVar = nullptr;
    Value *fragCoord() { /* one FragCoord variable, loaded where asked */
        Type *v4 = FixedVectorType::get(F32, 4);
        if (!fragCoordVar) fragCoordVar = interfaceVar("frag_coord", v4, ASInput, {{DecBuiltIn, BIFragCoord}});
        return B.CreateLoad(v4, fragCoordVar);
    }

    // Resources
    // Metal gives each stage its own buffer, texture and sampler indices; in one Vulkan descriptor set the
    // fragment stage's bindings sit 300 above the vertex stage's.
    int bindingBase() const { return stage == Stage::Fragment ? 300 : 0; }
    Value *handle(Type *t, int binding, StringRef name) {
        binding += bindingBase();
        auto *str = B.CreateGlobalString(name, ("name." + name).str());
        FunctionCallee f = spv("resource.handlefrombinding", t, {I32, I32, I32, I32, str->getType()}, {t});
        return B.CreateCall(f, {B.getInt32(0), B.getInt32(binding), B.getInt32(1), B.getInt32(0), str});
    }
    // A texture type from Metal's name for it: texture2d<float, sample>, depth2d<float>, texture2d_array<half, read>...
    Type *imageType(StringRef tn, bool &half) {
        half = tn.contains("<half");
        Type *el = tn.contains("<uint") ? I32 : tn.contains("<int") || tn.contains("<short") ? I32 : F32;
        unsigned dim = tn.starts_with("texture1d") ? 0 : tn.starts_with("texture3d") ? 2 : tn.contains("cube") ? 3 : 1;
        unsigned depth = tn.starts_with("depth") ? 1 : 0, arrayed = tn.contains("_array") ? 1 : 0,
                 ms = tn.contains("_ms") ? 1 : 0;
        unsigned sampled = tn.contains("read_write") || tn.contains(", write") ? 2 : 1;
        unsigned format = 0; // Unknown: the backend and Vulkan's *WithoutFormat features
        return TargetExtType::get(C, "spirv.Image", {el}, {dim, depth, arrayed, ms, sampled, format});
    }
    Type *samplerType() { return TargetExtType::get(C, "spirv.Sampler"); }
    Type *bufferType(bool writable) {
        return TargetExtType::get(C, "spirv.VulkanBuffer", {ArrayType::get(I32, 0)}, {12u, writable ? 1u : 0u});
    }

    // Buffers as words
    Value *wordPtr(Buffer *b, Value *wordIndex) {
        FunctionCallee f = spv("resource.getpointer", PtrSB, {b->handleTy, I32}, {PtrSB, b->handleTy, I32});
        return B.CreateCall(f, {b->handle, wordIndex});
    }
    Value *loadWord(Buffer *b, Value *byteOff) { return B.CreateLoad(I32, wordPtr(b, B.CreateLShr(byteOff, 2))); }
    Value *load(Buffer *b, Value *off, Type *t) {
        if (auto *v = dyn_cast<FixedVectorType>(t)) {
            Value *r = PoisonValue::get(t);
            uint64_t es = AirDL.getTypeStoreSize(v->getElementType());
            for (unsigned i = 0; i < v->getNumElements(); i++)
                r = B.CreateInsertElement(r, load(b, B.CreateAdd(off, B.getInt32(i * es)), v->getElementType()), i);
            return r;
        }
        if (auto *a = dyn_cast<ArrayType>(t)) {
            Value *r = PoisonValue::get(t);
            uint64_t es = AirDL.getTypeAllocSize(a->getElementType());
            for (unsigned i = 0; i < a->getNumElements(); i++)
                r = B.CreateInsertValue(r, load(b, B.CreateAdd(off, B.getInt32(i * es)), a->getElementType()), i);
            return r;
        }
        if (auto *s = dyn_cast<StructType>(t)) {
            Value *r = PoisonValue::get(t);
            const StructLayout *sl = AirDL.getStructLayout(s);
            for (unsigned i = 0; i < s->getNumElements(); i++)
                r = B.CreateInsertValue(r, load(b, B.CreateAdd(off, B.getInt32(sl->getElementOffset(i))), s->getElementType(i)), i);
            return r;
        }
        unsigned bits = t->getPrimitiveSizeInBits();
        if (bits == 32) return B.CreateBitCast(loadWord(b, off), t);
        if (bits == 64) {
            Value *lo = B.CreateZExt(loadWord(b, off), I64), *hi = B.CreateZExt(loadWord(b, B.CreateAdd(off, B.getInt32(4))), I64);
            return B.CreateBitCast(B.CreateOr(lo, B.CreateShl(hi, 32)), t);
        }
        if (bits == 16 || bits == 8 || t->isIntegerTy(1)) {
            Value *w = loadWord(b, off);
            Value *shift = B.CreateShl(B.CreateAnd(off, 3), 3);
            Value *v = B.CreateLShr(w, shift);
            if (t->isIntegerTy(1)) return B.CreateICmpNE(B.CreateAnd(v, 0xff), B.getInt32(0));
            Value *n = B.CreateTrunc(v, IntegerType::get(C, bits));
            return B.CreateBitCast(n, t);
        }
        problem("load of " + std::to_string(bits) + "-bit type from a buffer");
        return PoisonValue::get(t);
    }
    void storeWord(Buffer *b, Value *byteOff, Value *w) { B.CreateStore(w, wordPtr(b, B.CreateLShr(byteOff, 2))); }
    void store(Buffer *b, Value *off, Value *v) {
        Type *t = v->getType();
        if (auto *vt = dyn_cast<FixedVectorType>(t)) {
            uint64_t es = AirDL.getTypeStoreSize(vt->getElementType());
            for (unsigned i = 0; i < vt->getNumElements(); i++)
                store(b, B.CreateAdd(off, B.getInt32(i * es)), B.CreateExtractElement(v, i));
            return;
        }
        if (auto *a = dyn_cast<ArrayType>(t)) {
            uint64_t es = AirDL.getTypeAllocSize(a->getElementType());
            for (unsigned i = 0; i < a->getNumElements(); i++) store(b, B.CreateAdd(off, B.getInt32(i * es)), B.CreateExtractValue(v, i));
            return;
        }
        if (auto *s = dyn_cast<StructType>(t)) {
            const StructLayout *sl = AirDL.getStructLayout(s);
            for (unsigned i = 0; i < s->getNumElements(); i++)
                store(b, B.CreateAdd(off, B.getInt32(sl->getElementOffset(i))), B.CreateExtractValue(v, i));
            return;
        }
        unsigned bits = t->getPrimitiveSizeInBits();
        if (bits == 32) return storeWord(b, off, B.CreateBitCast(v, I32));
        if (bits == 64) {
            Value *x = B.CreateBitCast(v, I64);
            storeWord(b, off, B.CreateTrunc(x, I32));
            storeWord(b, B.CreateAdd(off, B.getInt32(4)), B.CreateTrunc(B.CreateLShr(x, 32), I32));
            return;
        }
        if (bits == 16 || bits == 8 || t->isIntegerTy(1)) { /* read, merge, write: not atomic, which these shaders never need */
            unsigned storeBits = t->isIntegerTy(1) ? 8 : bits;
            Value *w = loadWord(b, off);
            Value *shift = B.CreateShl(B.CreateAnd(off, 3), 3);
            Value *mask = B.CreateShl(B.getInt32(storeBits == 16 ? 0xffff : 0xff), shift);
            Value *raw = t->isIntegerTy(1) ? B.CreateZExt(v, I32)
                                           : B.CreateZExt(B.CreateBitCast(v, IntegerType::get(C, storeBits)), I32);
            Value *n = B.CreateShl(raw, shift);
            storeWord(b, off, B.CreateOr(B.CreateAnd(w, B.CreateNot(mask)), n));
            return;
        }
        problem("store of " + std::to_string(bits) + "-bit type to a buffer");
    }

    // The byte offset a GEP adds, in Metal's layout.
    Value *gepOffset(GetElementPtrInst *g) {
        Value *off = B.getInt32(0);
        for (gep_type_iterator gti = gep_type_begin(g), e = gep_type_end(g); gti != e; ++gti) {
            Value *idx = gti.getOperand();
            if (StructType *st = gti.getStructTypeOrNull()) {
                unsigned field = (unsigned)cast<ConstantInt>(idx)->getZExtValue();
                off = B.CreateAdd(off, B.getInt32((uint32_t)AirDL.getStructLayout(st)->getElementOffset(field)));
            } else {
                uint64_t size = gti.getSequentialElementStride(AirDL);
                Value *i = B.CreateSExtOrTrunc(idx, I32);
                off = B.CreateAdd(off, B.CreateMul(i, B.getInt32((uint32_t)size)));
            }
        }
        return off;
    }

    // Follows every pointer derived from a buffer argument: offsets for the pointers, word accesses for the
    // loads and stores. Instructions are rewritten in a dominance-respecting order (the function's own).
    void lowerBuffers() {
        bool changed = true;
        std::vector<Instruction *> dead;
        // Phis first get an offset phi with no incoming values; they are filled once every offset exists.
        std::vector<std::pair<PHINode *, PHINode *>> phis;
        for (int round = 0; changed && round < 8; round++) {
            changed = false;
            for (Instruction &I : instructions(main)) {
                if (offsetOf.count(&I) || std::find(dead.begin(), dead.end(), &I) != dead.end()) continue;
                auto from = [&](Value *p) -> Buffer * { auto it = bufferOf.find(p); return it == bufferOf.end() ? nullptr : it->second; };
                if (auto *g = dyn_cast<GetElementPtrInst>(&I)) {
                    if (Buffer *b = from(g->getPointerOperand())) {
                        B.SetInsertPoint(g);
                        offsetOf[g] = B.CreateAdd(offsetOf[g->getPointerOperand()], gepOffset(g));
                        bufferOf[g] = b, dead.push_back(g), changed = true;
                    }
                } else if (auto *c = dyn_cast<CastInst>(&I)) {
                    if (c->getType()->isPointerTy())
                        if (Buffer *b = from(c->getOperand(0))) offsetOf[c] = offsetOf[c->getOperand(0)], bufferOf[c] = b, dead.push_back(c), changed = true;
                } else if (auto *p = dyn_cast<PHINode>(&I)) {
                    if (!p->getType()->isPointerTy()) continue;
                    Buffer *b = nullptr;
                    for (Value *v : p->incoming_values()) if ((b = from(v))) break;
                    if (b) {
                        B.SetInsertPoint(p);
                        PHINode *o = B.CreatePHI(I32, p->getNumIncomingValues());
                        phis.push_back({p, o});
                        offsetOf[p] = o, bufferOf[p] = b, dead.push_back(p), changed = true;
                    }
                } else if (auto *s = dyn_cast<SelectInst>(&I)) {
                    if (!s->getType()->isPointerTy()) continue;
                    Buffer *b = from(s->getTrueValue());
                    if (b && from(s->getFalseValue()) == b) {
                        B.SetInsertPoint(s);
                        offsetOf[s] = B.CreateSelect(s->getCondition(), offsetOf[s->getTrueValue()], offsetOf[s->getFalseValue()]);
                        bufferOf[s] = b, dead.push_back(s), changed = true;
                    }
                }
            }
        }
        for (auto [p, o] : phis)
            for (unsigned i = 0; i < p->getNumIncomingValues(); i++) {
                Value *v = p->getIncomingValue(i);
                o->addIncoming(offsetOf.count(v) ? offsetOf[v] : (Value *)B.getInt32(0), p->getIncomingBlock(i));
                if (!offsetOf.count(v)) problem("a pointer phi mixing a buffer with something else");
            }
        // Loads, stores, memcpy through those pointers.
        std::vector<Instruction *> work;
        for (Instruction &I : instructions(main)) work.push_back(&I);
        for (Instruction *I : work) {
            if (auto *l = dyn_cast<LoadInst>(I)) {
                auto it = bufferOf.find(l->getPointerOperand());
                if (it == bufferOf.end()) continue;
                B.SetInsertPoint(l);
                l->replaceAllUsesWith(load(it->second, offsetOf[l->getPointerOperand()], l->getType()));
                dead.push_back(l);
            } else if (auto *s = dyn_cast<StoreInst>(I)) {
                auto it = bufferOf.find(s->getPointerOperand());
                if (it == bufferOf.end()) continue;
                B.SetInsertPoint(s);
                store(it->second, offsetOf[s->getPointerOperand()], s->getValueOperand());
                dead.push_back(s);
            } else if (auto *m = dyn_cast<MemCpyInst>(I)) {
                auto src = bufferOf.find(m->getSource());
                if (src == bufferOf.end()) continue;
                auto *len = dyn_cast<ConstantInt>(m->getLength());
                if (!len || len->getZExtValue() % 4) { problem("memcpy from a buffer of unknown or odd length"); continue; }
                B.SetInsertPoint(m);
                for (uint64_t k = 0; k < len->getZExtValue(); k += 4) {
                    Value *w = loadWord(src->second, B.CreateAdd(offsetOf[m->getSource()], B.getInt32((uint32_t)k)));
                    B.CreateStore(w, B.CreateConstGEP1_64(Type::getInt8Ty(C), m->getDest(), k));
                }
                dead.push_back(m);
            } else if (isa<IntrinsicInst>(I) && (cast<IntrinsicInst>(I)->getIntrinsicID() == Intrinsic::lifetime_start ||
                                                 cast<IntrinsicInst>(I)->getIntrinsicID() == Intrinsic::lifetime_end)) {
                continue;
            } else {
                for (Value *op : I->operands())
                    if (bufferOf.count(op) && !isa<GetElementPtrInst>(I) && !isa<CastInst>(I) && !isa<PHINode>(I) && !isa<SelectInst>(I)) {
                        std::string s;
                        raw_string_ostream os(s);
                        I->print(os);
                        problem("a buffer pointer used by: " + s);
                        break;
                    }
            }
        }
        for (auto it = dead.rbegin(); it != dead.rend(); ++it) {
            Instruction *I = *it;
            if (!I->use_empty()) I->replaceAllUsesWith(PoisonValue::get(I->getType()));
            I->eraseFromParent();
        }
    }

    // air.* calls
    Value *imageOf(Value *v) {
        auto it = imageHandles.find(v);
        if (it != imageHandles.end()) return it->second;
        std::string description;
        raw_string_ostream out(description);
        v->print(out);
        problem("cannot resolve texture operand: " + description);
        return nullptr;
    }
    Value *samplerOf(Value *v) {
        auto it = samplerHandles.find(v);
        if (it != samplerHandles.end()) return it->second;
        if (auto *g = dyn_cast<GlobalVariable>(v)) { /* a constant sampler: its own binding, its state in the reflection */
            IRBuilderBase::InsertPointGuard guard(B);
            B.SetInsertPoint(&*main->getEntryBlock().getFirstInsertionPt());
            int k = nextConstSampler++;
            Value *h = handle(samplerType(), 176 + k, ("const_sampler_" + std::to_string(k)));
            samplerHandles[v] = h;
            std::string init;
            raw_string_ostream os(init);
            if (g->hasInitializer()) g->getInitializer()->print(os);
            reflection += "sampler " + std::to_string(bindingBase() + 176 + k) + " constant " + g->getName().str() + " " + init + "\n";
            return h;
        }
        problem("a sampler that is not an argument");
        return nullptr;
    }

    // The result of a texture call is {value, residency}: the value, widened or narrowed to what the shader
    // asked for, and residency 0 (resident).
    void replaceSampleResult(CallInst *call, Value *v) {
        Type *rt = call->getType();
        Type *want = isa<StructType>(rt) ? cast<StructType>(rt)->getElementType(0) : rt;
        if (v->getType() != want) {
            if (want->getScalarType()->isHalfTy() && v->getType()->getScalarType()->isFloatTy()) v = B.CreateFPTrunc(v, want);
            else if (want->getScalarType()->isIntegerTy() && v->getType()->getScalarType()->isIntegerTy()) v = B.CreateSExtOrTrunc(v, want);
        }
        if (isa<StructType>(rt)) {
            Value *r = B.CreateInsertValue(PoisonValue::get(rt), v, 0);
            r = B.CreateInsertValue(r, ConstantInt::get(cast<StructType>(rt)->getElementType(1), 0), 1);
            call->replaceAllUsesWith(r);
        } else {
            call->replaceAllUsesWith(v);
        }
    }

    bool lowerTexture(CallInst *call, StringRef name) {
        bool qWidth = name.starts_with("air.get_width_texture_");
        bool qHeight = name.starts_with("air.get_height_texture_");
        bool qDepth = name.starts_with("air.get_depth_texture_");
        bool qArray = name.starts_with("air.get_array_size_texture_");
        bool qMips = name.starts_with("air.get_num_mip_levels_texture_");
        if (qWidth || qHeight || qDepth || qArray || qMips) {
            Value *img = imageOf(call->getArgOperand(0));
            if (!img) return true;
            Type *it = img->getType();
            auto *ext = cast<TargetExtType>(it);
            unsigned dim = ext->getIntParameter(0);
            bool arrayed = ext->getIntParameter(2) == 1;
            bool ms = ext->getIntParameter(3) == 1;
            bool isStorage = ext->getIntParameter(4) == 2;
            unsigned comp = (dim == 0 ? 1 : dim == 2 ? 3 : 2) + (arrayed ? 1 : 0);
            Value *res;
            if (qMips && (isStorage || ms)) {
                res = B.getInt32(1);
            } else if (qArray && !arrayed) {
                res = B.getInt32(1);
            } else if (qDepth && dim != 2) {
                res = B.getInt32(1);
            } else if (qHeight && dim == 0) {
                res = B.getInt32(1);
            } else {
                Value *dims;
                if (isStorage) {
                    Intrinsic::ID id = comp == 1 ? Intrinsic::spv_resource_getdimensions_x
                                     : comp == 2 ? Intrinsic::spv_resource_getdimensions_xy
                                                 : Intrinsic::spv_resource_getdimensions_xyz;
                    dims = B.CreateCall(Intrinsic::getOrInsertDeclaration(&M, id, {it}), {img});
                } else if (ms) {
                    Intrinsic::ID id = comp <= 2 ? Intrinsic::spv_resource_getdimensions_ms_xy
                                                 : Intrinsic::spv_resource_getdimensions_ms_xyz;
                    dims = B.CreateCall(Intrinsic::getOrInsertDeclaration(&M, id, {it}), {img});
                } else {
                    Intrinsic::ID id = comp == 1 ? Intrinsic::spv_resource_getdimensions_levels_x
                                     : comp == 2 ? Intrinsic::spv_resource_getdimensions_levels_xy
                                                 : Intrinsic::spv_resource_getdimensions_levels_xyz;
                    Value *lod = (!qMips && !qArray && call->arg_size() >= 2)
                                     ? B.CreateZExtOrTrunc(call->getArgOperand(1), I32)
                                     : B.getInt32(0);
                    dims = B.CreateCall(Intrinsic::getOrInsertDeclaration(&M, id, {it}), {img, lod});
                }
                unsigned lane = qWidth ? 0 : qHeight ? 1 : qDepth ? 2 : qArray ? (dim == 0 ? 1 : 2) : comp;
                if (!dims->getType()->isVectorTy()) res = dims;
                else if (lane < cast<FixedVectorType>(dims->getType())->getNumElements())
                    res = B.CreateExtractElement(dims, (uint64_t)lane);
                else res = B.getInt32(1);
            }
            if (res->getType() != call->getType()) res = B.CreateZExtOrTrunc(res, call->getType());
            call->replaceAllUsesWith(res);
            return true;
        }
        bool sample = name.starts_with("air.sample_texture_"), read = name.starts_with("air.read_texture_"),
             write = name.starts_with("air.write_texture_");
        if (!sample && !read && !write) return false;
        Value *img = imageOf(call->getArgOperand(0));
        if (!img) return true;
        Type *it = img->getType();
        auto *ext = cast<TargetExtType>(it);
        Type *el = ext->getTypeParameter(0);
        Type *v4 = FixedVectorType::get(el, 4);
        bool arrayed = ext->getIntParameter(2) == 1;
        if (sample) {
            Value *smp = samplerOf(call->getArgOperand(1));
            if (!smp) return true;
            Value *coord = call->getArgOperand(2);
            if (ext->getIntParameter(0) == 1 && !ext->getIntParameter(3) && ext->getIntParameter(4) == 1 &&
                coord->getType() == FixedVectorType::get(F32, 2)) {
                if (auto *shc = dyn_cast<CallInst>(smp); shc && shc->arg_size() > 1 && isa<ConstantInt>(shc->getArgOperand(1))) {
                    unsigned sb = (unsigned)cast<ConstantInt>(shc->getArgOperand(1))->getZExtValue();
                    Value *flag = unnormFlag[sb];
                    if (!flag) {
                        IRBuilderBase::InsertPointGuard guard(B);
                        B.SetInsertPoint(&*main->getEntryBlock().getFirstInsertionPt());
                        FunctionCallee sc = M.getOrInsertFunction("_Z20__spirv_SpecConstantii", I32, I32, I32);
                        flag = B.CreateICmpNE(B.CreateCall(sc, {B.getInt32(4000 + sb), B.getInt32(0)}), B.getInt32(0));
                        unnormFlag[sb] = flag;
                        reflection += "unnorm_samp " + std::to_string(sb) + "\n";
                    }
                    Function *gd = Intrinsic::getOrInsertDeclaration(&M, Intrinsic::spv_resource_getdimensions_levels_xy, {it});
                    Value *dims = B.CreateCall(gd, {img, B.getInt32(0)});
                    Value *xy = B.CreateShuffleVector(dims, {0, 1});
                    Value *fdims = B.CreateUIToFP(xy, FixedVectorType::get(F32, 2));
                    coord = B.CreateSelect(flag, B.CreateFDiv(coord, fdims), coord);
                }
            }
            unsigned k = 3;
            if (arrayed) { /* the layer comes as its own operand: one more coordinate for SPIR-V */
                Value *layer = B.CreateUIToFP(call->getArgOperand(3), F32);
                unsigned n = coord->getType()->isVectorTy() ? cast<FixedVectorType>(coord->getType())->getNumElements() : 1;
                Value *c = PoisonValue::get(FixedVectorType::get(F32, n + 1));
                for (unsigned i = 0; i < n; i++) c = B.CreateInsertElement(c, n == 1 && !coord->getType()->isVectorTy() ? coord : B.CreateExtractElement(coord, i), i);
                coord = B.CreateInsertElement(c, layer, n);
                k = 4;
            }
            Value *offset = call->getArgOperand(k + 1);
            bool lod = cast<ConstantInt>(call->getArgOperand(k + 2))->isOne();
            Value *bias = call->getArgOperand(k + 3);
            if (stage == Stage::Kernel && !lod) /* no derivatives in compute: Metal samples level 0 (plus any bias) */
                lod = true, bias = isa<ConstantFP>(bias) ? bias : ConstantFP::get(F32, 0.0);
            bool zeroBias = isa<ConstantFP>(bias) && cast<ConstantFP>(bias)->isZero();
            Value *r;
            Type *coordTy = coord->getType(), *offTy = offset->getType();
            if (lod) {
                FunctionCallee f = spv("resource.samplelevel", v4, {it, samplerType(), coordTy, F32, offTy}, {v4, it, samplerType(), coordTy, offTy});
                r = B.CreateCall(f, {img, smp, coord, bias, offset});
            } else if (!zeroBias) {
                FunctionCallee f = spv("resource.samplebias", v4, {it, samplerType(), coordTy, F32, offTy}, {v4, it, samplerType(), coordTy, offTy});
                r = B.CreateCall(f, {img, smp, coord, bias, offset});
            } else {
                FunctionCallee f = spv("resource.sample", v4, {it, samplerType(), coordTy, offTy}, {v4, it, samplerType(), coordTy, offTy});
                r = B.CreateCall(f, {img, smp, coord, offset});
            }
            replaceSampleResult(call, r);
            return true;
        }
        if (read) { /* (texture, coord, [layer], lod, access): a fetch */
            Value *coordIn = call->getArgOperand(1);
            unsigned n = coordIn->getType()->isVectorTy() ? cast<FixedVectorType>(coordIn->getType())->getNumElements() : 1;
            Value *coord = coordIn->getType()->isVectorTy() ? B.CreateZExt(coordIn, FixedVectorType::get(I32, n)) : B.CreateZExt(coordIn, I32);
            if (arrayed) {
                Value *c = PoisonValue::get(FixedVectorType::get(I32, n + 1));
                for (unsigned i = 0; i < n; i++)
                    c = B.CreateInsertElement(c, n == 1 && !coord->getType()->isVectorTy() ? coord : B.CreateExtractElement(coord, i), i);
                coord = B.CreateInsertElement(c, B.CreateZExt(call->getArgOperand(2), I32), n);
            }
            Value *lodv = B.CreateZExt(call->getArgOperand(arrayed ? 3 : 2), I32);
            FunctionCallee f = spv("resource.load.level", v4, {it, coord->getType(), I32, coord->getType()}, {v4, it, coord->getType(), I32, coord->getType()});
            replaceSampleResult(call, B.CreateCall(f, {img, coord, lodv, Constant::getNullValue(coord->getType())}));
            return true;
        }
        /* a write: (texture, coord, [layer], colour, lod, access), as OpImageWrite through a texel pointer */
        Value *coordIn = call->getArgOperand(1);
        unsigned n = coordIn->getType()->isVectorTy() ? cast<FixedVectorType>(coordIn->getType())->getNumElements() : 1;
        Value *coord = coordIn->getType()->isVectorTy() ? B.CreateZExt(coordIn, FixedVectorType::get(I32, n)) : B.CreateZExt(coordIn, I32);
        unsigned k = 2;
        if (arrayed) {
            Value *c = PoisonValue::get(FixedVectorType::get(I32, n + 1));
            for (unsigned i = 0; i < n; i++) c = B.CreateInsertElement(c, n == 1 && !coord->getType()->isVectorTy() ? coord : B.CreateExtractElement(coord, i), i);
            coord = B.CreateInsertElement(c, B.CreateZExt(call->getArgOperand(2), I32), n);
            k = 3;
        }
        Value *colour = call->getArgOperand(k);
        auto *ct = cast<FixedVectorType>(colour->getType());
        if (ct->getElementType() != el) {
            Type *want = FixedVectorType::get(el, ct->getNumElements());
            colour = el->isFloatingPointTy() ? B.CreateFPExt(colour, want)
                     : ct->getElementType()->isFloatingPointTy() ? B.CreateFPToSI(colour, want) : B.CreateZExt(colour, want);
        }
        if (ct->getNumElements() != 4) {
            Value *c4 = Constant::getNullValue(v4);
            for (unsigned i = 0; i < ct->getNumElements() && i < 4; i++) c4 = B.CreateInsertElement(c4, B.CreateExtractElement(colour, i), i);
            colour = c4;
        }
        /* Adreno cannot store to BGRA8: the replay binds an RGBA8 view of such an image and sets specialization
           constant 2000 + binding, and the colour is swapped to match */
        if (auto *hc = dyn_cast<CallInst>(img); hc && hc->arg_size() > 1 && isa<ConstantInt>(hc->getArgOperand(1)) &&
                                                  cast<FixedVectorType>(colour->getType())->getNumElements() == 4) {
            unsigned binding = (unsigned)cast<ConstantInt>(hc->getArgOperand(1))->getZExtValue();
            FunctionCallee sc = M.getOrInsertFunction("_Z20__spirv_SpecConstantii", I32, I32, I32);
            Value *swap = B.CreateICmpNE(B.CreateCall(sc, {B.getInt32(2000 + binding), B.getInt32(0)}), B.getInt32(0));
            colour = B.CreateSelect(swap, B.CreateShuffleVector(colour, {2, 1, 0, 3}), colour);
            reflection += "swap_rb " + std::to_string(binding) + "\n";
        }
        FunctionCallee gp = spv("resource.getpointer", PtrSB, {it, coord->getType()}, {PtrSB, it, coord->getType()});
        B.CreateStore(colour, B.CreateCall(gp, {img, coord}));
        return true; /* the caller erases the call */
    }

    Value *vecSplat(Value *like, double v) {
        Type *t = like->getType();
        return ConstantFP::get(t, v);
    }

    bool lowerMath(CallInst *call, StringRef name) {
        if (!name.starts_with("air.")) return false;
        StringRef op = name.drop_front(4);
        op.consume_front("fast_");
        op = op.take_until([](char c) { return c == '.'; });
        Type *t = call->getType();
        auto a = [&](unsigned i) { return call->getArgOperand(i); };
        auto matchInt = [&](Value *v) -> Value * {
            Type *el = t->getScalarType();
            if (v->getType()->getScalarType() != el) {
                Type *castTy = v->getType()->isVectorTy()
                                   ? (Type *)FixedVectorType::get(el, cast<FixedVectorType>(v->getType())->getNumElements())
                                   : el;
                v = B.CreateZExtOrTrunc(v, castTy);
            }
            if (auto *vt = dyn_cast<FixedVectorType>(t); vt && !v->getType()->isVectorTy())
                v = B.CreateVectorSplat(vt->getNumElements(), v);
            return v;
        };
        Value *r = nullptr;
        /* integer max/min/clamp/abs: air.max.s.v2i32, air.min.u.i32... (VideoToolbox's VTMTSComputeFunction) */
        bool sgn = name.contains(".s."), uns = name.contains(".u.");
        if ((sgn || uns) && t->isIntOrIntVectorTy() && (op == "max" || op == "min")) {
            Intrinsic::ID id = op == "max" ? (sgn ? Intrinsic::smax : Intrinsic::umax) : (sgn ? Intrinsic::smin : Intrinsic::umin);
            r = intrinsic(id, {a(0), a(1)}, t);
        } else if ((sgn || uns) && t->isIntOrIntVectorTy() && (op == "max3" || op == "min3")) {
            Intrinsic::ID id = op == "max3" ? (sgn ? Intrinsic::smax : Intrinsic::umax) : (sgn ? Intrinsic::smin : Intrinsic::umin);
            r = intrinsic(id, {intrinsic(id, {a(0), a(1)}, t), a(2)}, t);
        } else if ((sgn || uns) && t->isIntOrIntVectorTy() && op == "median3") {
            Intrinsic::ID idMax = sgn ? Intrinsic::smax : Intrinsic::umax;
            Intrinsic::ID idMin = sgn ? Intrinsic::smin : Intrinsic::umin;
            Value *abMin = intrinsic(idMin, {a(0), a(1)}, t);
            Value *abMax = intrinsic(idMax, {a(0), a(1)}, t);
            r = intrinsic(idMax, {abMin, intrinsic(idMin, {abMax, a(2)}, t)}, t);
        } else if ((sgn || uns) && t->isIntOrIntVectorTy() && op == "clamp") {
            r = intrinsic(sgn ? Intrinsic::smin : Intrinsic::umin, {intrinsic(sgn ? Intrinsic::smax : Intrinsic::umax, {a(0), a(1)}, t), a(2)}, t);
        } else if (sgn && t->isIntOrIntVectorTy() && op == "abs") {
            r = B.CreateCall(Intrinsic::getOrInsertDeclaration(&M, Intrinsic::abs, {t}), {a(0), B.getFalse()});
        } else if (t->isIntOrIntVectorTy() && (op == "clz" || op == "ctz")) {
            Intrinsic::ID id = op == "clz" ? Intrinsic::ctlz : Intrinsic::cttz;
            r = B.CreateCall(Intrinsic::getOrInsertDeclaration(&M, id, {t}), {a(0), B.getFalse()});
        } else if (t->isIntOrIntVectorTy() && op == "popcount") {
            r = intrinsic(Intrinsic::ctpop, {a(0)}, t);
        } else if (t->isIntOrIntVectorTy() && op == "reverse_bits") {
            r = intrinsic(Intrinsic::bitreverse, {a(0)}, t);
        } else if ((sgn || uns) && t->isIntOrIntVectorTy() && (op == "add_sat" || op == "sub_sat")) {
            Intrinsic::ID id = op == "add_sat" ? (sgn ? Intrinsic::sadd_sat : Intrinsic::uadd_sat)
                                               : (sgn ? Intrinsic::ssub_sat : Intrinsic::usub_sat);
            r = intrinsic(id, {a(0), a(1)}, t);
        } else if ((sgn || uns) && t->isIntOrIntVectorTy() && op == "mulhi" && call->arg_size() >= 2) {
            unsigned bits = t->getScalarSizeInBits();
            if (bits == 8 || bits == 16) {
                Type *wt = IntegerType::get(C, 32);
                if (auto *vt = dyn_cast<FixedVectorType>(t)) wt = FixedVectorType::get(wt, vt->getNumElements());
                Value *wa = sgn ? B.CreateSExt(a(0), wt) : B.CreateZExt(a(0), wt);
                Value *wb = sgn ? B.CreateSExt(a(1), wt) : B.CreateZExt(a(1), wt);
                Value *prod = B.CreateMul(wa, wb);
                Constant *sh = ConstantInt::get(wt, bits);
                r = B.CreateTrunc(sgn ? B.CreateAShr(prod, sh) : B.CreateLShr(prod, sh), t);
            } else if (bits == 32) {
                Value *x = a(0), *y = a(1);
                Constant *c16 = ConstantInt::get(t, 16), *c31 = ConstantInt::get(t, 31), *m16 = ConstantInt::get(t, 0xffffu);
                Value *x0 = B.CreateAnd(x, m16), *x1 = B.CreateLShr(x, c16);
                Value *y0 = B.CreateAnd(y, m16), *y1 = B.CreateLShr(y, c16);
                Value *lo0 = B.CreateMul(x0, y0);
                Value *t1 = B.CreateAdd(B.CreateMul(x1, y0), B.CreateLShr(lo0, c16));
                Value *t2 = B.CreateAdd(B.CreateMul(x0, y1), B.CreateAnd(t1, m16));
                Value *uhi = B.CreateAdd(B.CreateAdd(B.CreateMul(x1, y1), B.CreateLShr(t1, c16)), B.CreateLShr(t2, c16));
                if (sgn) {
                    Value *adjX = B.CreateAnd(B.CreateAShr(x, c31), y);
                    Value *adjY = B.CreateAnd(B.CreateAShr(y, c31), x);
                    r = B.CreateSub(B.CreateSub(uhi, adjX), adjY);
                } else {
                    r = uhi;
                }
            } else {
                return false;
            }
        } else if (t->isIntOrIntVectorTy() && op == "rotate" && call->arg_size() >= 2) {
            unsigned bits = t->getScalarSizeInBits();
            if (!bits || (bits & (bits - 1)) != 0) return false;
            Constant *mask = ConstantInt::get(t, bits - 1);
            Constant *cBits = ConstantInt::get(t, bits);
            Value *shift = matchInt(a(1));
            Value *s = B.CreateAnd(shift, mask);
            Value *inv = B.CreateAnd(B.CreateSub(cBits, s), mask);
            r = B.CreateOr(B.CreateShl(a(0), s), B.CreateLShr(a(0), inv));
        } else if ((sgn || uns) && t->isIntOrIntVectorTy() && op == "extract_bits" && call->arg_size() >= 3) {
            unsigned bits = t->getScalarSizeInBits();
            if (bits < 2) return false;
            auto promote32 = [&](Value *v) -> Value * {
                unsigned srcBits = v->getType()->getScalarSizeInBits();
                unsigned wideBits = srcBits > 32 ? srcBits : 32;
                Type *wt = IntegerType::get(C, wideBits);
                if (auto *vt = dyn_cast<FixedVectorType>(t)) wt = FixedVectorType::get(wt, vt->getNumElements());
                if (auto *vt = dyn_cast<FixedVectorType>(t); vt && !v->getType()->isVectorTy()) {
                    Value *sv = B.CreateZExtOrTrunc(v, IntegerType::get(C, wideBits));
                    return B.CreateVectorSplat(vt->getNumElements(), sv);
                }
                return srcBits == wideBits ? v : B.CreateZExt(v, wt);
            };
            Value *offW = promote32(a(1)), *cntW = promote32(a(2));
            Type *wt = offW->getType();
            Constant *cZero = ConstantInt::get(t, 0), *cOne = ConstantInt::get(t, 1);
            Constant *cBits = ConstantInt::get(t, bits), *cMaxShift = ConstantInt::get(t, bits - 1);
            Constant *cAllOnes = ConstantInt::get(t, ~0ull);
            Constant *cZeroW = ConstantInt::get(wt, 0), *cBitsW = ConstantInt::get(wt, bits), *cMaxShiftW = ConstantInt::get(wt, bits - 1);
            Value *off = B.CreateTrunc(intrinsic(Intrinsic::umin, {offW, cMaxShiftW}, wt), t);
            Value *cntClamp = B.CreateTrunc(intrinsic(Intrinsic::umin, {cntW, cBitsW}, wt), t);
            Value *cntLess = intrinsic(Intrinsic::umin, {cntClamp, cMaxShift}, t);
            Value *mLess = B.CreateSub(B.CreateShl(cOne, cntLess), cOne);
            Value *isFull = B.CreateICmpUGE(cntClamp, cBits);
            Value *mask = B.CreateSelect(isFull, cAllOnes, mLess);
            Value *uval = B.CreateAnd(B.CreateLShr(a(0), off), mask);
            Value *val = uval;
            if (sgn) {
                Value *cntDec = B.CreateSub(intrinsic(Intrinsic::umax, {cntClamp, cOne}, t), cOne);
                Value *shiftUp = B.CreateSub(cMaxShift, cntDec);
                val = B.CreateAShr(B.CreateShl(uval, shiftUp), shiftUp);
            }
            Value *validOff = B.CreateICmpULT(offW, cBitsW);
            Value *isZeroCnt = B.CreateICmpEQ(cntW, cZeroW);
            r = B.CreateSelect(isZeroCnt, cZero, B.CreateSelect(validOff, val, cZero));
        } else if (t->isIntOrIntVectorTy() && op == "insert_bits" && call->arg_size() >= 4) {
            unsigned bits = t->getScalarSizeInBits();
            if (bits < 2) return false;
            auto promote32 = [&](Value *v) -> Value * {
                unsigned srcBits = v->getType()->getScalarSizeInBits();
                unsigned wideBits = srcBits > 32 ? srcBits : 32;
                Type *wt = IntegerType::get(C, wideBits);
                if (auto *vt = dyn_cast<FixedVectorType>(t)) wt = FixedVectorType::get(wt, vt->getNumElements());
                if (auto *vt = dyn_cast<FixedVectorType>(t); vt && !v->getType()->isVectorTy()) {
                    Value *sv = B.CreateZExtOrTrunc(v, IntegerType::get(C, wideBits));
                    return B.CreateVectorSplat(vt->getNumElements(), sv);
                }
                return srcBits == wideBits ? v : B.CreateZExt(v, wt);
            };
            Value *offW = promote32(a(2)), *cntW = promote32(a(3));
            Type *wt = offW->getType();
            Constant *cZero = ConstantInt::get(t, 0), *cOne = ConstantInt::get(t, 1);
            Constant *cBits = ConstantInt::get(t, bits), *cMaxShift = ConstantInt::get(t, bits - 1);
            Constant *cAllOnes = ConstantInt::get(t, ~0ull);
            Constant *cZeroW = ConstantInt::get(wt, 0), *cBitsW = ConstantInt::get(wt, bits), *cMaxShiftW = ConstantInt::get(wt, bits - 1);
            Value *off = B.CreateTrunc(intrinsic(Intrinsic::umin, {offW, cMaxShiftW}, wt), t);
            Value *cntClamp = B.CreateTrunc(intrinsic(Intrinsic::umin, {cntW, cBitsW}, wt), t);
            Value *cntLess = intrinsic(Intrinsic::umin, {cntClamp, cMaxShift}, t);
            Value *mLess = B.CreateSub(B.CreateShl(cOne, cntLess), cOne);
            Value *mask = B.CreateSelect(B.CreateICmpEQ(cntW, cZeroW), cZero,
                                         B.CreateSelect(B.CreateICmpUGE(cntClamp, cBits), cAllOnes, mLess));
            Value *validOff = B.CreateICmpULT(offW, cBitsW);
            Value *fieldMask = B.CreateSelect(validOff, B.CreateShl(mask, off), cZero);
            Value *insBits = B.CreateSelect(validOff, B.CreateShl(B.CreateAnd(a(1), mask), off), cZero);
            r = B.CreateOr(B.CreateAnd(a(0), B.CreateNot(fieldMask)), insBits);
        } else
        if (op == "fmax" || op == "fmin") r = intrinsic(op == "fmax" ? Intrinsic::maxnum : Intrinsic::minnum, {a(0), a(1)}, t);
        else if (op == "fmax3") r = intrinsic(Intrinsic::maxnum, {intrinsic(Intrinsic::maxnum, {a(0), a(1)}, t), a(2)}, t);
        else if (op == "fmin3") r = intrinsic(Intrinsic::minnum, {intrinsic(Intrinsic::minnum, {a(0), a(1)}, t), a(2)}, t);
        else if (op == "fmedian3") {
            Value *abMin = intrinsic(Intrinsic::minnum, {a(0), a(1)}, t);
            Value *abMax = intrinsic(Intrinsic::maxnum, {a(0), a(1)}, t);
            r = intrinsic(Intrinsic::maxnum, {abMin, intrinsic(Intrinsic::minnum, {abMax, a(2)}, t)}, t);
        }
        else if (op == "saturate") r = intrinsic(Intrinsic::minnum, {intrinsic(Intrinsic::maxnum, {a(0), vecSplat(a(0), 0)}, t), vecSplat(a(0), 1)}, t);
        else if (op == "clamp") r = intrinsic(Intrinsic::minnum, {intrinsic(Intrinsic::maxnum, {a(0), a(1)}, t), a(2)}, t);
        else if (op == "sqrt") r = intrinsic(Intrinsic::sqrt, {a(0)}, t);
        else if (op == "rsqrt") r = B.CreateFDiv(vecSplat(a(0), 1), intrinsic(Intrinsic::sqrt, {a(0)}, t));
        else if (op == "recip") r = B.CreateFDiv(vecSplat(a(0), 1.0), a(0));
        else if (op == "fabs") r = intrinsic(Intrinsic::fabs, {a(0)}, t);
        else if (op == "fma") r = intrinsic(Intrinsic::fma, {a(0), a(1), a(2)}, t);
        else if (op == "mad" && call->arg_size() >= 3) r = B.CreateFAdd(B.CreateFMul(a(0), a(1)), a(2));
        else if (op == "fdim" && call->arg_size() >= 2)
            r = intrinsic(Intrinsic::maxnum, {B.CreateFSub(a(0), a(1)), vecSplat(a(0), 0.0)}, t);
        else if (op == "copysign") {
            unsigned bits = t->getScalarSizeInBits();
            Type *it = IntegerType::get(C, bits);
            if (auto *vt = dyn_cast<FixedVectorType>(t)) it = FixedVectorType::get(it, vt->getNumElements());
            Constant *sign = ConstantInt::get(it, APInt::getSignMask(bits));
            Value *va = B.CreateBitCast(a(0), it), *vs = B.CreateBitCast(a(1), it);
            r = B.CreateBitCast(B.CreateOr(B.CreateAnd(va, B.CreateNot(sign)), B.CreateAnd(vs, sign)), t);
        }
        else if (op == "fmod") {
            Value *q = intrinsic(Intrinsic::trunc, {B.CreateFDiv(a(0), a(1))}, t);
            r = B.CreateFSub(a(0), B.CreateFMul(a(1), q));
        }
        else if (op == "remainder" && call->arg_size() >= 2) {
            Value *q = intrinsic(Intrinsic::rint, {B.CreateFDiv(a(0), a(1))}, t);
            r = B.CreateFSub(a(0), B.CreateFMul(q, a(1)));
        }
        else if (op == "step") {
            Value *lt = B.CreateFCmpOLT(a(1), a(0));
            r = B.CreateSelect(lt, vecSplat(a(1), 0.0), vecSplat(a(1), 1.0));
        }
        else if (op == "smoothstep") {
            Value *u = B.CreateFDiv(B.CreateFSub(a(2), a(0)), B.CreateFSub(a(1), a(0)));
            Value *tc = intrinsic(Intrinsic::minnum, {intrinsic(Intrinsic::maxnum, {u, vecSplat(a(2), 0.0)}, t), vecSplat(a(2), 1.0)}, t);
            Value *threeMinusTwoT = B.CreateFSub(vecSplat(a(2), 3.0), B.CreateFMul(vecSplat(a(2), 2.0), tc));
            r = B.CreateFMul(B.CreateFMul(tc, tc), threeMinusTwoT);
        }
        else if (op == "floor") r = intrinsic(Intrinsic::floor, {a(0)}, t);
        else if (op == "ceil") r = intrinsic(Intrinsic::ceil, {a(0)}, t);
        else if (op == "trunc") r = intrinsic(Intrinsic::trunc, {a(0)}, t);
        else if (op == "rint") r = intrinsic(Intrinsic::rint, {a(0)}, t);
        else if (op == "round") r = intrinsic(Intrinsic::round, {a(0)}, t);
        else if (op == "fract") r = B.CreateFSub(a(0), intrinsic(Intrinsic::floor, {a(0)}, t));
        else if (op == "powr" || op == "pow") {
            /* Metal's pow on the edges, where a GPU's exp2(y * log2(x)) is not: pow(x, 0) = 1 and pow(0, y > 0) = 0
               (exp2(0 * -inf) is NaN: CoreAnimation's colour matching turned black into NaN, shown black or white),
               pow(0, y < 0) = inf, and pow of a negative x to a whole y keeps the sign of an odd one (powr: NaN) */
            Value *x = a(0), *y = a(1);
            Value *zero = ConstantFP::get(t, 0.0), *one = ConstantFP::get(t, 1.0);
            /* no NaN or infinity constants and no vector "and": Adreno's compiler fails pipelines that have them.
               pow(0, y < 0) is inf and a negative x to a fractional y NaN by themselves */
            Value *p = intrinsic(Intrinsic::pow, {intrinsic(Intrinsic::fabs, {x}, t), y}, t);
            p = B.CreateSelect(B.CreateFCmpOEQ(x, zero), B.CreateSelect(B.CreateFCmpOGT(y, zero), zero, p), p);
            Value *neg = B.CreateFCmpOLT(x, zero);
            Value *plain = intrinsic(Intrinsic::pow, {x, y}, t);
            if (op == "pow") {
                Value *whole = B.CreateFCmpOEQ(intrinsic(Intrinsic::trunc, {y}, t), y);
                Value *half_y = B.CreateFMul(y, ConstantFP::get(t, 0.5));
                Value *odd = B.CreateFCmpONE(intrinsic(Intrinsic::trunc, {half_y}, t), half_y);
                p = B.CreateSelect(neg, B.CreateSelect(whole, B.CreateSelect(odd, B.CreateFNeg(p), p), plain), p);
            } else p = B.CreateSelect(neg, plain, p);
            r = B.CreateSelect(B.CreateFCmpOEQ(y, zero), one, p);
        }
        else if (op == "exp") r = intrinsic(Intrinsic::exp, {a(0)}, t);
        else if (op == "expm1") r = B.CreateFSub(intrinsic(Intrinsic::exp, {a(0)}, t), vecSplat(a(0), 1.0));
        else if (op == "exp2") r = intrinsic(Intrinsic::exp2, {a(0)}, t);
        else if (op == "exp10") r = intrinsic(Intrinsic::exp2, {B.CreateFMul(a(0), vecSplat(a(0), 3.3219280948873623))}, t);
        else if (op == "log") r = intrinsic(Intrinsic::log, {a(0)}, t);
        else if (op == "log1p") r = intrinsic(Intrinsic::log, {B.CreateFAdd(vecSplat(a(0), 1.0), a(0))}, t);
        else if (op == "log2") r = intrinsic(Intrinsic::log2, {a(0)}, t);
        else if (op == "log10") r = B.CreateFMul(intrinsic(Intrinsic::log2, {a(0)}, t), vecSplat(a(0), 0.3010299956639812));
        else if (op == "sin") r = intrinsic(Intrinsic::sin, {a(0)}, t);
        else if (op == "cos") r = intrinsic(Intrinsic::cos, {a(0)}, t);
        else if (op == "tan") r = intrinsic(Intrinsic::tan, {a(0)}, t);
        else if (op == "sinpi") r = intrinsic(Intrinsic::sin, {B.CreateFMul(a(0), vecSplat(a(0), 3.14159265358979323846))}, t);
        else if (op == "cospi") r = intrinsic(Intrinsic::cos, {B.CreateFMul(a(0), vecSplat(a(0), 3.14159265358979323846))}, t);
        else if (op == "tanpi") r = intrinsic(Intrinsic::tan, {B.CreateFMul(a(0), vecSplat(a(0), 3.14159265358979323846))}, t);
        else if (op == "asin") r = intrinsic(Intrinsic::asin, {a(0)}, t);
        else if (op == "acos") r = intrinsic(Intrinsic::acos, {a(0)}, t);
        else if (op == "atan") r = intrinsic(Intrinsic::atan, {a(0)}, t);
        else if (op == "asinpi") r = B.CreateFMul(intrinsic(Intrinsic::asin, {a(0)}, t), vecSplat(a(0), 0.31830988618379067));
        else if (op == "acospi") r = B.CreateFMul(intrinsic(Intrinsic::acos, {a(0)}, t), vecSplat(a(0), 0.31830988618379067));
        else if (op == "atanpi") r = B.CreateFMul(intrinsic(Intrinsic::atan, {a(0)}, t), vecSplat(a(0), 0.31830988618379067));
        else if (op == "radians") r = B.CreateFMul(a(0), vecSplat(a(0), 0.017453292519943295));
        else if (op == "degrees") r = B.CreateFMul(a(0), vecSplat(a(0), 57.29577951308232));
        else if (op == "sinh") r = intrinsic(Intrinsic::sinh, {a(0)}, t);
        else if (op == "cosh") r = intrinsic(Intrinsic::cosh, {a(0)}, t);
        else if (op == "tanh") r = intrinsic(Intrinsic::tanh, {a(0)}, t);
        else if (op == "asinh") {
            Value *x = a(0);
            r = intrinsic(Intrinsic::log, {B.CreateFAdd(x, intrinsic(Intrinsic::sqrt, {B.CreateFAdd(B.CreateFMul(x, x), vecSplat(x, 1.0))}, t))}, t);
        } else if (op == "acosh") {
            Value *x = a(0);
            r = intrinsic(Intrinsic::log, {B.CreateFAdd(x, intrinsic(Intrinsic::sqrt, {B.CreateFSub(B.CreateFMul(x, x), vecSplat(x, 1.0))}, t))}, t);
        } else if (op == "atanh") {
            Value *x = a(0), *one = vecSplat(x, 1.0);
            r = B.CreateFMul(vecSplat(x, 0.5), intrinsic(Intrinsic::log, {B.CreateFDiv(B.CreateFAdd(one, x), B.CreateFSub(one, x))}, t));
        }
        else if (op == "sincos" || op == "sincospi") {
            Type *st = a(0)->getType();
            Value *ang = op == "sincospi" ? B.CreateFMul(a(0), vecSplat(a(0), 3.14159265358979323846)) : a(0);
            Value *s = intrinsic(Intrinsic::sin, {ang}, st);
            Value *c = intrinsic(Intrinsic::cos, {ang}, st);
            if (auto *strTy = dyn_cast<StructType>(t); strTy && strTy->getNumElements() >= 2) {
                r = B.CreateInsertValue(B.CreateInsertValue(PoisonValue::get(t), s, 0), c, 1);
            } else if (call->arg_size() >= 2 && a(1)->getType()->isPointerTy()) {
                B.CreateStore(c, a(1));
                r = s;
            } else {
                return false;
            }
        }
        else if (op == "atan2") r = intrinsic(Intrinsic::atan2, {a(0), a(1)}, t);
        else if (op == "atan2pi") r = B.CreateFMul(intrinsic(Intrinsic::atan2, {a(0), a(1)}, t), vecSplat(a(0), 0.31830988618379067));
        else if (op == "hypot" && call->arg_size() >= 2) {
            if (t->getScalarSizeInBits() == 16) {
                Type *ft = Type::getFloatTy(C);
                if (auto *vt = dyn_cast<FixedVectorType>(t)) ft = FixedVectorType::get(ft, vt->getNumElements());
                Value *fx = B.CreateFPExt(a(0), ft), *fy = B.CreateFPExt(a(1), ft);
                r = B.CreateFPTrunc(intrinsic(Intrinsic::sqrt, {B.CreateFAdd(B.CreateFMul(fx, fx), B.CreateFMul(fy, fy))}, ft), t);
            } else {
                Value *x = a(0), *y = a(1);
                r = intrinsic(Intrinsic::sqrt, {B.CreateFAdd(B.CreateFMul(x, x), B.CreateFMul(y, y))}, t);
            }
        } else if (op == "ldexp" && call->arg_size() >= 2) {
            Value *e = a(1);
            if (auto *vt = dyn_cast<FixedVectorType>(t); vt && !e->getType()->isVectorTy()) {
                e = B.CreateVectorSplat(vt->getNumElements(), e);
            }
            if (e->getType()->isFPOrFPVectorTy()) {
                if (e->getType() != t) {
                    e = e->getType()->getScalarSizeInBits() < t->getScalarSizeInBits() ? B.CreateFPExt(e, t) : B.CreateFPTrunc(e, t);
                }
            } else {
                e = B.CreateSIToFP(e, t);
            }
            Value *halfE = B.CreateFMul(e, vecSplat(a(0), 0.5));
            Value *e1 = intrinsic(Intrinsic::floor, {halfE}, t);
            Value *e2 = B.CreateFSub(e, e1);
            r = B.CreateFMul(B.CreateFMul(a(0), intrinsic(Intrinsic::exp2, {e1}, t)), intrinsic(Intrinsic::exp2, {e2}, t));
        }
        else if (op == "sign") {
            Type *ty = a(0)->getType();
            Value *pos = B.CreateUIToFP(B.CreateFCmpOGT(a(0), ConstantFP::get(ty, 0)), ty);
            Value *neg = B.CreateUIToFP(B.CreateFCmpOLT(a(0), ConstantFP::get(ty, 0)), ty);
            r = B.CreateFSub(pos, neg);
        } else if (op == "mix") r = B.CreateFAdd(a(0), B.CreateFMul(B.CreateFSub(a(1), a(0)), a(2)));
        else if (op == "dot") {
            FunctionCallee f = spv("fdot", t, {a(0)->getType(), a(1)->getType()}, {a(0)->getType()});
            r = B.CreateCall(f, {a(0), a(1)});
        } else if (op == "length") {
            Value *x = a(0);
            if (!x->getType()->isVectorTy()) r = intrinsic(Intrinsic::fabs, {x}, t);
            else {
                FunctionCallee f = spv("fdot", t, {x->getType(), x->getType()}, {x->getType()});
                r = intrinsic(Intrinsic::sqrt, {B.CreateCall(f, {x, x})}, t);
            }
        } else if (op == "length_squared") {
            Value *x = a(0);
            if (!x->getType()->isVectorTy()) r = B.CreateFMul(x, x);
            else {
                FunctionCallee f = spv("fdot", t, {x->getType(), x->getType()}, {x->getType()});
                r = B.CreateCall(f, {x, x});
            }
        } else if (op == "distance") {
            Value *d = B.CreateFSub(a(0), a(1));
            if (!d->getType()->isVectorTy()) r = intrinsic(Intrinsic::fabs, {d}, t);
            else {
                FunctionCallee f = spv("fdot", t, {d->getType(), d->getType()}, {d->getType()});
                r = intrinsic(Intrinsic::sqrt, {B.CreateCall(f, {d, d})}, t);
            }
        } else if (op == "distance_squared" && call->arg_size() >= 2) {
            Value *d = B.CreateFSub(a(0), a(1));
            if (!d->getType()->isVectorTy()) r = B.CreateFMul(d, d);
            else {
                FunctionCallee f = spv("fdot", t, {d->getType(), d->getType()}, {d->getType()});
                r = B.CreateCall(f, {d, d});
            }
        } else if (op == "normalize") {
            Value *x = a(0);
            if (!x->getType()->isVectorTy()) {
                r = B.CreateFDiv(x, intrinsic(Intrinsic::fabs, {x}, t));
            } else {
                auto *vt = cast<FixedVectorType>(t);
                Type *st = vt->getElementType();
                FunctionCallee f = spv("fdot", st, {t, t}, {t});
                Value *len = intrinsic(Intrinsic::sqrt, {B.CreateCall(f, {x, x})}, st);
                r = B.CreateFDiv(x, B.CreateVectorSplat(vt->getNumElements(), len));
            }
        } else if (op == "cross") {
            Value *va = a(0), *vb = a(1);
            if (auto *vt = dyn_cast<FixedVectorType>(t); vt && vt->getNumElements() == 3) {
                Value *a_yzx = B.CreateShuffleVector(va, {1, 2, 0}), *b_zxy = B.CreateShuffleVector(vb, {2, 0, 1});
                Value *a_zxy = B.CreateShuffleVector(va, {2, 0, 1}), *b_yzx = B.CreateShuffleVector(vb, {1, 2, 0});
                r = B.CreateFSub(B.CreateFMul(a_yzx, b_zxy), B.CreateFMul(a_zxy, b_yzx));
            } else {
                return false;
            }
        } else if (op == "reflect") {
            Value *vi = a(0), *vn = a(1);
            if (!t->isVectorTy()) {
                Value *d = B.CreateFMul(vn, vi);
                r = B.CreateFSub(vi, B.CreateFMul(ConstantFP::get(t, 2.0), B.CreateFMul(d, vn)));
            } else {
                auto *vt = cast<FixedVectorType>(t);
                Type *st = vt->getElementType();
                FunctionCallee f = spv("fdot", st, {t, t}, {t});
                Value *d = B.CreateVectorSplat(vt->getNumElements(), B.CreateCall(f, {vn, vi}));
                r = B.CreateFSub(vi, B.CreateFMul(vecSplat(vi, 2.0), B.CreateFMul(d, vn)));
            }
        } else if (op == "faceforward" && call->arg_size() >= 3) {
            Value *N = a(0), *I = a(1), *Nref = a(2);
            Type *st = t->isVectorTy() ? cast<FixedVectorType>(t)->getElementType() : t;
            Value *d = t->isVectorTy()
                           ? B.CreateCall(spv("fdot", st, {t, t}, {t}), {Nref, I})
                           : B.CreateFMul(Nref, I);
            r = B.CreateSelect(B.CreateFCmpOLT(d, ConstantFP::get(st, 0.0)), N, B.CreateFNeg(N));
        } else if (op == "refract" && call->arg_size() >= 3) {
            Value *I = a(0), *N = a(1), *etaIn = a(2);
            auto *vt = dyn_cast<FixedVectorType>(t);
            Type *st = vt ? vt->getElementType() : t;
            Value *etaS = etaIn->getType()->isVectorTy() ? B.CreateExtractElement(etaIn, (uint64_t)0) : etaIn;
            Value *etaV = vt ? (etaIn->getType()->isVectorTy() ? etaIn : B.CreateVectorSplat(vt->getNumElements(), etaS)) : etaS;
            Value *ndoti = vt ? B.CreateCall(spv("fdot", st, {t, t}, {t}), {N, I}) : B.CreateFMul(N, I);
            Value *one = ConstantFP::get(st, 1.0);
            Value *zero = ConstantFP::get(st, 0.0);
            Value *eta2 = B.CreateFMul(etaS, etaS);
            Value *ndoti2 = B.CreateFMul(ndoti, ndoti);
            Value *k = B.CreateFSub(one, B.CreateFMul(eta2, B.CreateFSub(one, ndoti2)));
            Value *kSafe = intrinsic(Intrinsic::maxnum, {k, zero}, st);
            Value *factorS = B.CreateFAdd(B.CreateFMul(etaS, ndoti), intrinsic(Intrinsic::sqrt, {kSafe}, st));
            Value *factorV = vt ? B.CreateVectorSplat(vt->getNumElements(), factorS) : factorS;
            Value *res = B.CreateFSub(B.CreateFMul(etaV, I), B.CreateFMul(factorV, N));
            r = B.CreateSelect(B.CreateFCmpOLT(k, zero), ConstantFP::get(t, 0.0), res);
        } else if (op == "isnan" || op == "isinf" || op == "isfinite" || op == "signbit" || op == "isnormal") {
            Value *x = a(0);
            unsigned bits = x->getType()->getScalarSizeInBits();
            if (op == "isnan") {
                Value *cond = B.CreateFCmpUNO(x, x);
                r = t == cond->getType() ? cond : B.CreateZExt(cond, t);
            } else if (bits == 16 || bits == 32) {
                Type *it = IntegerType::get(C, bits);
                if (auto *vt = dyn_cast<FixedVectorType>(x->getType())) it = FixedVectorType::get(it, vt->getNumElements());
                Value *xi = B.CreateBitCast(x, it);
                uint64_t expMask = bits == 32 ? 0x7f800000u : 0x7c00u;
                uint64_t absMask = bits == 32 ? 0x7fffffffu : 0x7fffu;
                uint64_t sgnMask = bits == 32 ? 0x80000000u : 0x8000u;
                Value *cond;
                if (op == "signbit") {
                    cond = B.CreateICmpNE(B.CreateAnd(xi, ConstantInt::get(it, sgnMask)), ConstantInt::get(it, 0));
                } else if (op == "isinf") {
                    cond = B.CreateICmpEQ(B.CreateAnd(xi, ConstantInt::get(it, absMask)), ConstantInt::get(it, expMask));
                } else if (op == "isnormal") {
                    uint64_t expLsb = bits == 32 ? 0x00800000u : 0x0400u;
                    Value *exp = B.CreateAnd(xi, ConstantInt::get(it, expMask));
                    cond = B.CreateICmpULT(B.CreateSub(exp, ConstantInt::get(it, expLsb)),
                                           ConstantInt::get(it, expMask - expLsb));
                } else {
                    cond = B.CreateICmpNE(B.CreateAnd(xi, ConstantInt::get(it, expMask)), ConstantInt::get(it, expMask));
                }
                r = t == cond->getType() ? cond : B.CreateZExt(cond, t);
            } else {
                return false;
            }
        } else if ((op == "isordered" || op == "isunordered") && call->arg_size() >= 2) {
            Value *cond = op == "isordered" ? B.CreateFCmpORD(a(0), a(1)) : B.CreateFCmpUNO(a(0), a(1));
            r = t == cond->getType() ? cond : B.CreateZExt(cond, t);
        } else if (op == "fwidth" || op == "dfdx" || op == "dfdy") {
            StringRef s = op == "fwidth" ? "fwidth" : op == "dfdx" ? "ddx" : "ddy";
            Value *x = a(0), *wide = x;
            if (x->getType()->getScalarType()->isHalfTy()) wide = B.CreateFPExt(x, interfaceType(x->getType()));
            FunctionCallee f = spv(s, wide->getType(), {wide->getType()}, {wide->getType()});
            r = B.CreateCall(f, {wide});
            if (wide != x) r = B.CreateFPTrunc(r, t);
        } else if (op == "any" || op == "all") {
            FunctionCallee f = spv(op, t, {a(0)->getType()}, {a(0)->getType()});
            r = B.CreateCall(f, {a(0)});
        } else if (op == "convert") {
            // air.convert.{f,s,u}.TO.{f,s,u}.FROM
            SmallVector<StringRef, 6> parts;
            name.split(parts, '.');
            char to = parts.size() > 2 ? parts[2][0] : 'f', from = parts.size() > 4 ? parts[4][0] : 'f';
            Value *x = a(0);
            Type *xt = x->getType();
            if (to == 'f' && from == 'f') r = xt->getScalarSizeInBits() < t->getScalarSizeInBits() ? B.CreateFPExt(x, t) : B.CreateFPTrunc(x, t);
            else if (to == 'f') r = from == 's' ? B.CreateSIToFP(x, t) : B.CreateUIToFP(x, t);
            else if (from == 'f' && t->getScalarType()->isIntegerTy(1)) { /* to bool: through a 32-bit integer */
                Type *wide = t->isVectorTy() ? (Type *)FixedVectorType::get(I32, cast<FixedVectorType>(t)->getNumElements()) : I32;
                r = B.CreateICmpNE(B.CreateFPToUI(x, wide), Constant::getNullValue(wide));
            } else if (from == 'f') r = to == 's' ? B.CreateFPToSI(x, t) : B.CreateFPToUI(x, t);
            else r = to == 's' ? B.CreateSExtOrTrunc(x, t) : B.CreateZExtOrTrunc(x, t);
        } else if (op == "unpack") { /* unpack.{unorm4x8,snorm4x8,unorm2x16,snorm2x16} */
            Value *w = a(0);
            Type *et = cast<FixedVectorType>(t)->getElementType();
            bool isSnorm = name.contains("snorm");
            bool is2x16 = name.contains("2x16");
            unsigned lanes = is2x16 ? 2 : 4;
            unsigned laneBits = is2x16 ? 16 : 8;
            uint32_t laneMask = is2x16 ? 0xffffu : 0xffu;
            double scale = isSnorm ? (is2x16 ? 32767.0 : 127.0) : (is2x16 ? 65535.0 : 255.0);
            Value *v = PoisonValue::get(t);
            for (unsigned i = 0; i < lanes; i++) {
                Value *elem;
                if (isSnorm) {
                    unsigned topShift = 32 - laneBits;
                    Value *shifted = B.CreateShl(w, topShift - laneBits * i);
                    Value *sext = B.CreateAShr(shifted, topShift);
                    Value *f = B.CreateFDiv(B.CreateSIToFP(sext, et), ConstantFP::get(et, scale));
                    elem = intrinsic(Intrinsic::minnum, {intrinsic(Intrinsic::maxnum, {f, ConstantFP::get(et, -1.0)}, et), ConstantFP::get(et, 1.0)}, et);
                } else {
                    Value *u = B.CreateAnd(B.CreateLShr(w, laneBits * i), laneMask);
                    elem = B.CreateFDiv(B.CreateUIToFP(u, et), ConstantFP::get(et, scale));
                }
                v = B.CreateInsertElement(v, elem, i);
            }
            r = v;
        } else if (op == "pack") { /* pack.{unorm4x8,snorm4x8,unorm2x16,snorm2x16} */
            Value *x = a(0);
            Type *et = cast<FixedVectorType>(x->getType())->getElementType();
            bool isSnorm = name.contains("snorm");
            bool is2x16 = name.contains("2x16");
            unsigned lanes = is2x16 ? 2 : 4;
            unsigned laneBits = is2x16 ? 16 : 8;
            uint32_t laneMask = is2x16 ? 0xffffu : 0xffu;
            double lo = isSnorm ? -1.0 : 0.0;
            double scale = isSnorm ? (is2x16 ? 32767.0 : 127.0) : (is2x16 ? 65535.0 : 255.0);
            Value *w = B.getInt32(0);
            for (unsigned i = 0; i < lanes; i++) {
                Value *c = B.CreateExtractElement(x, i);
                c = intrinsic(Intrinsic::minnum, {intrinsic(Intrinsic::maxnum, {c, ConstantFP::get(et, lo)}, et), ConstantFP::get(et, 1.0)}, et);
                Value *scaled = intrinsic(Intrinsic::round, {B.CreateFMul(c, ConstantFP::get(et, scale))}, et);
                Value *bitsVal = isSnorm ? B.CreateAnd(B.CreateFPToSI(scaled, I32), laneMask) : B.CreateFPToUI(scaled, I32);
                w = B.CreateOr(w, B.CreateShl(bitsVal, laneBits * i));
            }
            r = w;
        } else {
            return false;
        }
        call->replaceAllUsesWith(r);
        return true;
    }

    /* 0 / 0 is NaN, and a NaN spreads through every blend after it. CoreAnimation divides colours by their alpha
       (r / a) where a transparent pixel has a = 0 and r = 0: Apple's GPUs leave no NaN on screen there, Adreno does
       (black, and the antialiased edges of whatever is drawn over it turn black too). 0 / 0 is 0 here. */
    void guardDivisions() {
        std::vector<BinaryOperator *> divs;
        for (Instruction &I : instructions(main))
            if (auto *bo = dyn_cast<BinaryOperator>(&I); bo && bo->getOpcode() == Instruction::FDiv) divs.push_back(bo);
        for (BinaryOperator *d : divs) {
            Value *x = d->getOperand(0), *y = d->getOperand(1);
            if (auto *cy = dyn_cast<Constant>(y)) { /* a constant divisor with no zero in it needs no guard */
                bool zero = false;
                unsigned n = isa<FixedVectorType>(y->getType()) ? cast<FixedVectorType>(y->getType())->getNumElements() : 1;
                for (unsigned i = 0; i < n; i++) {
                    auto *e = dyn_cast_or_null<ConstantFP>(n == 1 && !isa<FixedVectorType>(y->getType()) ? cy : cy->getAggregateElement(i));
                    if (!e || e->isZero()) zero = true;
                }
                if (!zero) continue;
            }
            d->copyFastMathFlags(FastMathFlags()); /* no-NaN flags would let the optimizer fold the guard away */
            B.SetInsertPoint(d->getNextNode());
            Value *zero = ConstantFP::get(d->getType(), 0.0);
            /* x == 0 gives 0 whatever y is: 0 / y is 0 anyway, 0 / 0 too (no vector "and": Adreno fails those pipelines) */
            Value *sel = B.CreateSelect(B.CreateFCmpOEQ(x, zero), zero, d);
            d->replaceUsesWithIf(sel, [&](Use &u) { return u.getUser() != sel; });
        }
    }

    /* Metal's fast math lets a*b+c contract into one fma. The SPIR-V backend now does that everywhere (CoreAnimation's
       uber shader went from 20 fmas to 1273, many on half vectors) and Adreno's compiler then fails the pipeline:
       the backdrop fill and its gamma were never drawn. Multiplies and adds stay apart. */
    void noContraction() {
        std::vector<IntrinsicInst *> fused;
        for (Instruction &I : instructions(main)) {
            if (isa<FPMathOperator>(&I) && I.getFastMathFlags().allowContract()) I.setHasAllowContract(false);
            if (auto *ii = dyn_cast<IntrinsicInst>(&I); ii && ii->getIntrinsicID() == Intrinsic::fmuladd) fused.push_back(ii);
        }
        for (IntrinsicInst *ii : fused) { /* llvm.fmuladd, which the SPIR-V backend makes an fma */
            B.SetInsertPoint(ii);
            Value *r = B.CreateFAdd(B.CreateFMul(ii->getArgOperand(0), ii->getArgOperand(1)), ii->getArgOperand(2));
            ii->replaceAllUsesWith(r);
            ii->eraseFromParent();
        }
    }

    void lowerCalls() {
        std::vector<CallInst *> calls;
        for (Instruction &I : instructions(main))
            if (auto *c = dyn_cast<CallInst>(&I))
                if (c->getCalledFunction() && c->getCalledFunction()->getName().starts_with("air.")) calls.push_back(c);
        for (CallInst *c : calls) {
            StringRef name = c->getCalledFunction()->getName();
            B.SetInsertPoint(c);
            if (name == "air.discard_fragment") {
                B.CreateCall(Intrinsic::getOrInsertDeclaration(&M, Intrinsic::spv_discard));
                c->eraseFromParent();
            } else if (name.starts_with("air.wg.barrier")) {
                B.CreateCall(Intrinsic::getOrInsertDeclaration(&M, Intrinsic::spv_all_memory_barrier_with_group_sync));
                c->eraseFromParent();
            } else if (lowerTexture(c, name) || lowerMath(c, name)) {
                if (c->use_empty()) c->eraseFromParent();
                else { c->replaceAllUsesWith(PoisonValue::get(c->getType())); c->eraseFromParent(); }
            } else {
                problem("no translation for " + name.str());
            }
        }
    }

    // The entry point
    bool run() {
        NamedMDNode *md = nullptr;
        for (auto [n, s] : {std::pair{"air.vertex", Stage::Vertex}, {"air.fragment", Stage::Fragment}, {"air.kernel", Stage::Kernel}})
            if ((md = M.getNamedMetadata(n)) && md->getNumOperands()) { stage = s; break; } else md = nullptr;
        if (!md) { problem("no entry point"); return false; }
        MDNode *e = md->getOperand(0);
        entry = cast<Function>(cast<ValueAsMetadata>(e->getOperand(0))->getValue());
        MDNode *outs = stage == Stage::Kernel ? nullptr : cast<MDNode>(e->getOperand(1));
        MDNode *args = cast<MDNode>(e->getOperand(stage == Stage::Kernel ? 2 : 2));
        if (stage == Stage::Kernel && e->getNumOperands() > 2) args = cast<MDNode>(e->getOperand(2));
        reflection += std::string("stage ") + (stage == Stage::Vertex ? "vertex" : stage == Stage::Fragment ? "fragment" : "compute") + " " + entry->getName().str() + "\n";

        // 1. Everything into the entry point.
        for (Function &f : M)
            if (&f != entry && !f.isDeclaration()) { f.removeFnAttr(Attribute::NoInline); f.addFnAttr(Attribute::AlwaysInline); }
        {
            ModulePassManager mpm;
            LoopAnalysisManager lam; FunctionAnalysisManager fam; CGSCCAnalysisManager cam; ModuleAnalysisManager mam;
            PassBuilder pb;
            pb.registerModuleAnalyses(mam); pb.registerCGSCCAnalyses(cam); pb.registerFunctionAnalyses(fam); pb.registerLoopAnalyses(lam);
            pb.crossRegisterProxies(lam, fam, cam, mam);
            mpm.addPass(AlwaysInlinerPass());
            if (stage == Stage::Kernel) mpm.addPass(createModuleToFunctionPassAdaptor(InstCombinePass()));
            mpm.run(M, mam);
        }

        // 2. main(), with entry's body.
        main = Function::Create(FunctionType::get(Type::getVoidTy(C), false), GlobalValue::ExternalLinkage, "main", M);
        main->addFnAttr("hlsl.shader", stage == Stage::Vertex ? "vertex" : stage == Stage::Fragment ? "pixel" : "compute");
        if (stage == Stage::Kernel) main->addFnAttr("hlsl.numthreads", "64,1,1"); /* the real size comes from the pipeline: a spec constant later */
        BasicBlock *pro = BasicBlock::Create(C, "prologue", main);
        BasicBlock *oldEntry = &entry->getEntryBlock();
        main->splice(main->end(), entry);
        B.SetInsertPoint(pro);

        for (const MDOperand &op : args->operands()) {
            auto *a = cast<MDNode>(op.get());
            unsigned argno = (unsigned)mdInt(a->getOperand(0).get(), 0);
            if (argno >= entry->arg_size()) continue;
            Argument *arg = entry->getArg(argno);
            std::string kind = mdString(a, 1);
            std::string tn = after(a, "air.arg_type_name") ? cast<MDString>(after(a, "air.arg_type_name"))->getString().str() : "";
            std::string an = after(a, "air.arg_name") ? cast<MDString>(after(a, "air.arg_name"))->getString().str() : ("arg" + std::to_string(argno));
            int index = (int)mdInt(after(a, "air.location_index"), 0);
            Value *repl = nullptr;
            auto builtin = [&](int bi, Type *t, StringRef name) {
                /* The compute ids are uint3 in Vulkan; Metal lets a kernel take them as uint, uint2 or ushort2. */
                if (bi == BIGlobalInvocationId || bi == BIWorkgroupId || bi == BILocalInvocationId ||
                    bi == BIWorkgroupSize || bi == BINumWorkgroups) {
                    Type *v3 = FixedVectorType::get(B.getInt32Ty(), 3);
                    GlobalVariable *g = interfaceVar(name, v3, ASInput, {{DecBuiltIn, bi}});
                    Value *all = B.CreateLoad(v3, g);
                    Type *et = t->getScalarType();
                    if (auto *vt = dyn_cast<FixedVectorType>(t)) {
                        Value *r = PoisonValue::get(t);
                        for (unsigned i = 0; i < vt->getNumElements() && i < 3; i++)
                            r = B.CreateInsertElement(r, B.CreateZExtOrTrunc(B.CreateExtractElement(all, (uint64_t)i), et), (uint64_t)i);
                        return r;
                    }
                    return B.CreateZExtOrTrunc(B.CreateExtractElement(all, (uint64_t)0), et);
                }
                /* Vulkan wants integer builtins as 32-bit; Metal lets a shader take ushort vertex_id. */
                if (t->isIntegerTy() && t->getIntegerBitWidth() != 32) {
                    Type *i32 = B.getInt32Ty();
                    GlobalVariable *g = interfaceVar(name, i32, ASInput, {{DecBuiltIn, bi}});
                    return B.CreateZExtOrTrunc(B.CreateLoad(i32, g), t);
                }
                Type *it = interfaceType(t);
                GlobalVariable *g = interfaceVar(name, it, ASInput, {{DecBuiltIn, bi}});
                return fromInterface(B.CreateLoad(it, g), t);
            };
            if (kind == "air.texture") {
                bool half;
                Type *t = imageType(tn, half);
                Value *h = handle(t, 32 + index, an);
                imageHandles[arg] = h, imageTypes[arg] = t, imageHalf[arg] = half;
                reflection += "texture " + std::to_string(bindingBase() + 32 + index) + " " + tn + " " + an + "\n";
            } else if (kind == "air.sampler") {
                samplerHandles[arg] = handle(samplerType(), 160 + index, an);
                reflection += "sampler " + std::to_string(bindingBase() + 160 + index) + " " + an + "\n";
            } else if (kind == "air.buffer") {
                bool writable = has(a, "air.read_write") || has(a, "air.write");
                auto b = std::make_unique<Buffer>();
                b->handleTy = bufferType(writable);
                b->handle = handle(b->handleTy, index, an);
                b->writable = writable;
                // Where the bound range starts: Metal binds buffers at any offset, Vulkan's storage buffers only at
                // aligned ones, so the runtime binds from 0 and puts each offset in a table at binding 250.
                if (!offsets) {
                    offsets = std::make_unique<Buffer>();
                    offsets->handleTy = bufferType(false);
                    offsets->handle = handle(offsets->handleTy, 250, "trilith_offsets");
                    offsets->writable = false;
                    reflection += "offsets " + std::to_string(bindingBase() + 250) + "\n";
                }
                bufferOf[arg] = b.get(), offsetOf[arg] = loadWord(offsets.get(), B.getInt32(4 * index));
                reflection += "buffer " + std::to_string(bindingBase() + index) + (writable ? " rw " : " ro ") + tn + " " + an + "\n";
                buffers.push_back(std::move(b));
            } else if (kind == "air.fragment_input" || kind == "air.vertex_input") {
                std::string vname = mdString(a, 2);
                int loc = kind == "air.vertex_input" ? index : locationFor(vname);
                Type *it = interfaceType(arg->getType());
                auto decs = interpolation(a);
                decs.push_back({DecLocation, loc});
                GlobalVariable *g = interfaceVar(("in." + vname), it, ASInput, decs);
                repl = fromInterface(B.CreateLoad(it, g), arg->getType());
                reflection += "input " + std::to_string(loc) + " " + vname + "\n";
            } else if (kind == "air.render_target") {
                // Framebuffer fetch: the colour already in render target N. Read here from a copy of it the runtime
                // binds at 200+N (a sampled image), at this fragment's pixel.
                int rtIndex = (int)mdInt(a->getOperand(2).get(), 0);
                bool half;
                Type *t = imageType("texture2d<float, read>", half);
                Value *h = handle(t, 200 + rtIndex, ("dest_" + std::to_string(rtIndex)));
                Value *fc = fragCoord();
                Value *xy = B.CreateFPToSI(B.CreateShuffleVector(fc, {0, 1}), FixedVectorType::get(I32, 2));
                Type *v4 = FixedVectorType::get(F32, 4);
                FunctionCallee f = spv("resource.load.level", v4, {t, xy->getType(), I32, xy->getType()}, {v4, t, xy->getType(), I32, xy->getType()});
                Value *c = B.CreateCall(f, {h, xy, B.getInt32(0), Constant::getNullValue(xy->getType())});
                Type *want = arg->getType();
                if (!want->isVectorTy()) {
                    c = B.CreateExtractElement(c, (uint64_t)0);
                } else if (auto *vt = dyn_cast<FixedVectorType>(want); vt && vt->getNumElements() != 4) {
                    SmallVector<int, 4> m;
                    for (unsigned i = 0; i < vt->getNumElements(); i++) m.push_back((int)i);
                    c = B.CreateShuffleVector(c, m);
                }
                repl = want->getScalarType()->isHalfTy() ? B.CreateFPTrunc(c, want) : c;
                reflection += "dest_read " + std::to_string(bindingBase() + 200 + rtIndex) + " rt" + std::to_string(rtIndex) + "\n";
            } else if (kind == "air.position") repl = fragCoord();
            else if (kind == "air.vertex_id") repl = builtin(BIVertexIndex, arg->getType(), "vertex_index");
            else if (kind == "air.instance_id") repl = builtin(BIInstanceIndex, arg->getType(), "instance_index");
            else if (kind == "air.base_vertex") repl = builtin(BIBaseVertex, arg->getType(), "base_vertex");
            else if (kind == "air.base_instance") repl = builtin(BIBaseInstance, arg->getType(), "base_instance");
            else if (kind == "air.primitive_id") repl = builtin(BIPrimitiveId, arg->getType(), "primitive_id");
            else if (kind == "air.render_target_array_index") repl = builtin(BILayer, arg->getType(), "layer");
            else if (kind == "air.viewport_array_index") repl = builtin(BIViewportIndex, arg->getType(), "viewport_index");
            else if (kind == "air.front_facing") repl = builtin(BIFrontFacing, arg->getType(), "front_facing");
            else if (kind == "air.point_coord") repl = builtin(BIPointCoord, arg->getType(), "point_coord");
            else if (kind == "air.sample_id") repl = builtin(BISampleId, arg->getType(), "sample_id");
            else if (kind == "air.thread_position_in_grid") repl = builtin(BIGlobalInvocationId, arg->getType(), "global_id");
            else if (kind == "air.threadgroup_position_in_grid") repl = builtin(BIWorkgroupId, arg->getType(), "group_id");
            else if (kind == "air.thread_position_in_threadgroup") repl = builtin(BILocalInvocationId, arg->getType(), "local_id");
            else if (kind == "air.threads_per_threadgroup") repl = builtin(BIWorkgroupSize, arg->getType(), "workgroup_size");
            else if (kind == "air.threadgroups_per_grid") repl = builtin(BINumWorkgroups, arg->getType(), "num_workgroups");
            else if (kind == "air.threads_per_grid") {
                Value *ng = builtin(BINumWorkgroups, arg->getType(), "num_workgroups");
                Value *wg = builtin(BIWorkgroupSize, arg->getType(), "workgroup_size");
                repl = B.CreateMul(ng, wg);
            }
            else if (kind == "air.thread_index_in_threadgroup") repl = builtin(BILocalInvocationIndex, arg->getType(), "local_index");
            else if (kind == "air.thread_index_in_simdgroup") repl = builtin(BISubgroupLocalInvocationId, arg->getType(), "simd_lane");
            else if (kind == "air.threads_per_simdgroup") repl = builtin(BISubgroupSize, arg->getType(), "simd_size");
            else if (kind == "air.simdgroup_index_in_threadgroup") repl = builtin(BISubgroupId, arg->getType(), "simd_group");
            else if (kind == "air.simdgroups_per_threadgroup") repl = builtin(BINumSubgroups, arg->getType(), "num_subgroups");
            else problem("argument kind " + kind + " (" + an + ")");
            if (repl) {
                // A vector builtin read where Metal takes fewer components (uint2 position in grid, ...).
                arg->replaceAllUsesWith(repl);
            }
        }
        B.CreateBr(oldEntry);

        // 3. Outputs: every return becomes stores to the output variables.
        std::vector<GlobalVariable *> outVars;
        std::vector<Type *> outTypes;
        Type *rt = entry->getReturnType();
        if (outs && !rt->isVoidTy()) {
            auto fieldType = [&](unsigned i) -> Type * {
                if (auto *st = dyn_cast<StructType>(rt)) return st->getElementType(i);
                return rt;
            };
            unsigned i = 0;
            for (const MDOperand &op : outs->operands()) {
                auto *o = cast<MDNode>(op.get());
                std::string kind = mdString(o, 0);
                Type *ft = fieldType(i), *it = interfaceType(ft);
                GlobalVariable *g = nullptr;
                if (kind == "air.render_target") {
                    int rtIndex = (int)mdInt(o->getOperand(1).get(), 0);
                    g = interfaceVar(("out.rt" + std::to_string(rtIndex)), it, ASOutput, {{DecLocation, rtIndex}});
                    reflection += "render_target " + std::to_string(rtIndex) + "\n";
                } else if (kind == "air.position") {
                    g = interfaceVar("position", it, ASOutput, {{DecBuiltIn, BIPosition}});
                } else if (kind == "air.point_size") {
                    g = interfaceVar("point_size", it, ASOutput, {{DecBuiltIn, BIPointSize}});
                } else if (kind == "air.depth") {
                    g = interfaceVar("frag_depth", it, ASOutput, {{DecBuiltIn, BIFragDepth}});
                } else if (kind == "air.vertex_output") {
                    std::string vname = mdString(o, 1);
                    int loc = locationFor(vname);
                    auto decs = interpolation(o);
                    decs.push_back({DecLocation, loc});
                    g = interfaceVar(("out." + vname), it, ASOutput, decs);
                    reflection += "output " + std::to_string(loc) + " " + vname + "\n";
                } else {
                    problem("output kind " + kind);
                }
                outVars.push_back(g), outTypes.push_back(ft);
                i++;
            }
        }
        std::vector<ReturnInst *> rets;
        for (BasicBlock &bb : *main)
            if (auto *r = dyn_cast<ReturnInst>(bb.getTerminator())) rets.push_back(r);
        for (ReturnInst *r : rets) {
            B.SetInsertPoint(r);
            if (Value *v = r->getReturnValue()) {
                for (unsigned i = 0; i < outVars.size(); i++) {
                    if (!outVars[i]) continue;
                    Value *f = isa<StructType>(rt) ? B.CreateExtractValue(v, i) : v;
                    B.CreateStore(toInterface(f), outVars[i]);
                }
            }
            B.CreateRetVoid();
            r->eraseFromParent();
        }

        // 4. Texture and math calls, then buffers.
        lowerCalls();
        guardDivisions();
        noContraction();
        lowerBuffers();
        for (Argument &a : entry->args())
            if (!a.use_empty()) a.replaceAllUsesWith(PoisonValue::get(a.getType()));
        entry->eraseFromParent();

        // 5. A SPIR-V module: drop Metal's metadata, attributes and leftovers.
        for (auto it = M.named_metadata_begin(); it != M.named_metadata_end();) {
            NamedMDNode *n = &*it++;
            if (n->getName().starts_with("air.") || n->getName() == "llvm.module.flags" || n->getName() == "llvm.ident") n->eraseFromParent();
        }
        if (GlobalVariable *ctors = M.getGlobalVariable("llvm.global_ctors")) ctors->eraseFromParent();
        for (auto it = M.begin(); it != M.end();) {
            Function &f = *it++;
            if (&f != main && f.use_empty() && !f.getName().starts_with("llvm.spv")) f.eraseFromParent();
        }
        for (auto it = M.global_begin(); it != M.global_end();) {
            GlobalVariable &g = *it++;
            g.removeDeadConstantUsers();
            if (g.use_empty() && g.getName().starts_with("__air_sampler_state")) g.eraseFromParent();
        }
        for (Instruction &I : instructions(main)) {
            I.setMetadata(LLVMContext::MD_tbaa, nullptr);
            I.setMetadata(LLVMContext::MD_alias_scope, nullptr);
            I.setMetadata(LLVMContext::MD_noalias, nullptr);
            I.setMetadata("tbaa.struct", nullptr);
        }
        std::string triple = std::string("spirv1.6-unknown-vulkan1.3-") + (stage == Stage::Vertex ? "vertex" : stage == Stage::Fragment ? "pixel" : "compute");
        M.setTargetTriple(Triple(triple));
        M.setDataLayout("e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G10");
        return true;
    }
};

} // namespace

static bool translateAirModule(Module *m, LLVMContext &ctx) {
    problems.clear();
    reflection.clear();
    Translator t(*m);
    bool ok = t.run();
    // Tidy what was rewritten: the inliner left SROA-able allocas, the lowering many redundant words.
    if (ok) {
        LoopAnalysisManager lam; FunctionAnalysisManager fam; CGSCCAnalysisManager cam; ModuleAnalysisManager mam;
        PassBuilder pb;
        pb.registerModuleAnalyses(mam); pb.registerCGSCCAnalyses(cam); pb.registerFunctionAnalyses(fam); pb.registerLoopAnalyses(lam);
        pb.crossRegisterProxies(lam, fam, cam, mam);
        ModulePassManager mpm = pb.buildPerModuleDefaultPipeline(OptimizationLevel::O2);
        mpm.run(*m, mam);
    }
    // The optimiser folds `load i32` + bitcast into a load of another type through the word pointer, which the
    // SPIR-V backend cannot legalise (logical addressing): put the word loads and stores back.
    if (ok)
        for (Function &f : *m)
            for (BasicBlock &bb : f)
                for (auto it = bb.begin(); it != bb.end();) {
                    Instruction *I = &*it++;
                    IRBuilder<> b(I);
                    Type *w = Type::getInt32Ty(ctx);
                    if (auto *l = dyn_cast<LoadInst>(I); l && l->getPointerAddressSpace() == 11 && l->getType() != w &&
                                                          l->getType()->getPrimitiveSizeInBits() == 32) {
                        Value *v = b.CreateBitCast(b.CreateLoad(w, l->getPointerOperand()), l->getType());
                        l->replaceAllUsesWith(v);
                        l->eraseFromParent();
                    } else if (auto *st = dyn_cast<StoreInst>(I); st && st->getPointerAddressSpace() == 11 &&
                                                                st->getValueOperand()->getType() != w &&
                                                                st->getValueOperand()->getType()->getPrimitiveSizeInBits() == 32) {
                        b.CreateStore(b.CreateBitCast(st->getValueOperand(), w), st->getPointerOperand());
                        st->eraseFromParent();
                    }
                }
    // Horizontal reductions (the optimiser makes llvm.vector.reduce.* of fast-math sums) crash the SPIR-V
    // backend's pre-legaliser: write them out element by element.
    if (ok)
        for (Function &f : *m)
            for (BasicBlock &bb : f)
                for (auto it = bb.begin(); it != bb.end();) {
                    auto *c = dyn_cast<IntrinsicInst>(&*it++);
                    if (!c) continue;
                    Intrinsic::ID id = c->getIntrinsicID();
                    if (id == Intrinsic::copysign) { /* the magnitude of a with the sign of b, as bits */
                        IRBuilder<> b(c);
                        Type *ft = c->getType();
                        unsigned bits = ft->getScalarSizeInBits();
                        Type *it = IntegerType::get(ctx, bits);
                        if (auto *vt = dyn_cast<FixedVectorType>(ft)) it = FixedVectorType::get(it, vt->getNumElements());
                        Constant *sign = ConstantInt::get(it, APInt::getSignMask(bits));
                        Value *a = b.CreateBitCast(c->getArgOperand(0), it), *sg = b.CreateBitCast(c->getArgOperand(1), it);
                        Value *r = b.CreateOr(b.CreateAnd(a, b.CreateNot(sign)), b.CreateAnd(sg, sign));
                        c->replaceAllUsesWith(b.CreateBitCast(r, ft));
                        c->eraseFromParent();
                        continue;
                    }
                    bool fadd = id == Intrinsic::vector_reduce_fadd, fmul = id == Intrinsic::vector_reduce_fmul;
                    bool other = id == Intrinsic::vector_reduce_add || id == Intrinsic::vector_reduce_mul ||
                                 id == Intrinsic::vector_reduce_and || id == Intrinsic::vector_reduce_or ||
                                 id == Intrinsic::vector_reduce_xor || id == Intrinsic::vector_reduce_fmax ||
                                 id == Intrinsic::vector_reduce_fmin || id == Intrinsic::vector_reduce_smax ||
                                 id == Intrinsic::vector_reduce_smin || id == Intrinsic::vector_reduce_umax ||
                                 id == Intrinsic::vector_reduce_umin;
                    if (!fadd && !fmul && !other) continue;
                    IRBuilder<> b(c);
                    Value *vec = c->getArgOperand(fadd || fmul ? 1 : 0);
                    unsigned n = cast<FixedVectorType>(vec->getType())->getNumElements();
                    Value *acc = fadd || fmul ? c->getArgOperand(0) : b.CreateExtractElement(vec, (uint64_t)0);
                    for (unsigned i = fadd || fmul ? 0 : 1; i < n; i++) {
                        Value *e = b.CreateExtractElement(vec, (uint64_t)i);
                        switch (id) {
                        case Intrinsic::vector_reduce_fadd: acc = b.CreateFAdd(acc, e); break;
                        case Intrinsic::vector_reduce_fmul: acc = b.CreateFMul(acc, e); break;
                        case Intrinsic::vector_reduce_add: acc = b.CreateAdd(acc, e); break;
                        case Intrinsic::vector_reduce_mul: acc = b.CreateMul(acc, e); break;
                        case Intrinsic::vector_reduce_and: acc = b.CreateAnd(acc, e); break;
                        case Intrinsic::vector_reduce_or: acc = b.CreateOr(acc, e); break;
                        case Intrinsic::vector_reduce_xor: acc = b.CreateXor(acc, e); break;
                        case Intrinsic::vector_reduce_fmax: acc = b.CreateMaxNum(acc, e); break;
                        case Intrinsic::vector_reduce_fmin: acc = b.CreateMinNum(acc, e); break;
                        case Intrinsic::vector_reduce_smax: acc = b.CreateSelect(b.CreateICmpSGT(acc, e), acc, e); break;
                        case Intrinsic::vector_reduce_smin: acc = b.CreateSelect(b.CreateICmpSLT(acc, e), acc, e); break;
                        case Intrinsic::vector_reduce_umax: acc = b.CreateSelect(b.CreateICmpUGT(acc, e), acc, e); break;
                        default: acc = b.CreateSelect(b.CreateICmpULT(acc, e), acc, e); break;
                        }
                    }
                    c->replaceAllUsesWith(acc);
                    c->eraseFromParent();
                }
    // A phi or select of word pointers needs VariablePointers in SPIR-V: choose the word index instead.
    if (ok)
        for (Function &f : *m)
            for (BasicBlock &bb : f)
                for (auto it = bb.begin(); it != bb.end();) {
                    Instruction *I = &*it++;
                    if (!I->getType()->isPointerTy() || I->getType()->getPointerAddressSpace() != 11) continue;
                    auto gp = [](Value *v) -> CallInst * {
                        auto *c = dyn_cast<CallInst>(v);
                        return c && c->getCalledFunction() && c->getCalledFunction()->getName().starts_with("llvm.spv.resource.getpointer") ? c : nullptr;
                    };
                    if (auto *p = dyn_cast<PHINode>(I)) {
                        CallInst *first = gp(p->getIncomingValue(0));
                        bool same = first;
                        for (Value *v : p->incoming_values()) same = same && gp(v) && gp(v)->getArgOperand(0) == first->getArgOperand(0);
                        if (!same) continue;
                        IRBuilder<> b(p);
                        PHINode *idx = b.CreatePHI(first->getArgOperand(1)->getType(), p->getNumIncomingValues());
                        for (unsigned i = 0; i < p->getNumIncomingValues(); i++) idx->addIncoming(gp(p->getIncomingValue(i))->getArgOperand(1), p->getIncomingBlock(i));
                        b.SetInsertPoint(&*bb.getFirstInsertionPt());
                        Value *np = b.CreateCall(first->getCalledFunction(), {first->getArgOperand(0), idx});
                        p->replaceAllUsesWith(np);
                        p->eraseFromParent();
                    } else if (auto *sel = dyn_cast<SelectInst>(I)) {
                        CallInst *t = gp(sel->getTrueValue()), *e = gp(sel->getFalseValue());
                        if (!t || !e || t->getArgOperand(0) != e->getArgOperand(0)) continue;
                        IRBuilder<> b(sel);
                        Value *idx = b.CreateSelect(sel->getCondition(), t->getArgOperand(1), e->getArgOperand(1));
                        sel->replaceAllUsesWith(b.CreateCall(t->getCalledFunction(), {t->getArgOperand(0), idx}));
                        sel->eraseFromParent();
                    }
                }
    // The optimiser splits a load of a vector input (the compute ids, uint3) into loads of its elements at byte
    // offsets, which the SPIR-V backend cannot legalise: load the whole variable and take the element.
    if (ok)
        for (Function &f : *m)
            for (BasicBlock &bb : f)
                for (auto it = bb.begin(); it != bb.end();) {
                    auto *l = dyn_cast<LoadInst>(&*it++);
                    if (!l || l->getPointerAddressSpace() != ASInput) continue;
                    Value *pv = l->getPointerOperand()->stripPointerCasts();
                    uint64_t byte = 0;
                    if (auto *ce = dyn_cast<ConstantExpr>(l->getPointerOperand()); ce && ce->getOpcode() == Instruction::GetElementPtr) {
                        auto *gep = cast<GEPOperator>(ce);
                        APInt o(64, 0);
                        if (!gep->accumulateConstantOffset(m->getDataLayout(), o)) continue;
                        byte = o.getZExtValue(), pv = gep->getPointerOperand();
                    }
                    auto *g = dyn_cast<GlobalVariable>(pv);
                    auto *vt = g ? dyn_cast<FixedVectorType>(g->getValueType()) : nullptr;
                    if (!vt || l->getType() == vt) continue;
                    Type *element = vt->getElementType(), *loaded = l->getType();
                    uint64_t es = m->getDataLayout().getTypeAllocSize(element);
                    if (byte / es >= vt->getNumElements()) continue;
                    unsigned shift = (byte % es) * 8;
                    if (loaded != element && (!loaded->isIntegerTy() || !element->isIntegerTy() ||
                        shift + loaded->getIntegerBitWidth() > element->getIntegerBitWidth())) continue;
                    if (loaded == element && shift) continue;
                    IRBuilder<> lb(l);
                    Value *all = lb.CreateLoad(vt, g);
                    Value *part = lb.CreateExtractElement(all, byte / es);
                    if (shift) part = lb.CreateLShr(part, shift);
                    if (loaded != element) part = lb.CreateTrunc(part, loaded);
                    l->replaceAllUsesWith(part);
                    l->eraseFromParent();
                }
    // Local arrays addressed by byte offsets (getelementptr i8 / [N x i8], which the optimiser makes of
    // array[i]) crash the SPIR-V backend's pointer-cast legalizer (VideoToolbox's VTMTSComputeFunction):
    // every access becomes a typed getelementptr of the array, index = byte offset / element size.
    if (ok)
        for (Function &f : *m)
            for (BasicBlock &bb : f)
                for (Instruction &I : bb) {
                    auto *a = dyn_cast<AllocaInst>(&I);
                    auto *at = a ? dyn_cast<ArrayType>(a->getAllocatedType()) : nullptr;
                    if (!at) continue;
                    const DataLayout &dl = m->getDataLayout();
                    Type *elTy = at->getElementType();
                    uint64_t es = dl.getTypeAllocSize(elTy);
                    if (!es) continue;
                    Type *i64 = Type::getInt64Ty(ctx);
                    // Collect pointer instructions derived from the alloca, including PHIs and selects.
                    std::set<Value *> ptrs{a};
                    std::vector<Instruction *> order, mem;
                    bool fine = true;
                    bool expanded = true;
                    while (expanded && fine) {
                        expanded = false;
                        std::vector<Value *> cur(ptrs.begin(), ptrs.end());
                        for (Value *pv : cur) {
                            for (User *u : pv->users()) {
                                if (auto *g = dyn_cast<GetElementPtrInst>(u)) {
                                    if (g->getPointerOperand() != pv) { fine = false; break; }
                                    if (ptrs.insert(g).second) order.push_back(g), expanded = true;
                                } else if (auto *p = dyn_cast<PHINode>(u)) {
                                    if (!p->getType()->isPointerTy()) { fine = false; break; }
                                    if (ptrs.insert(p).second) order.push_back(p), expanded = true;
                                } else if (auto *sel = dyn_cast<SelectInst>(u)) {
                                    if (!sel->getType()->isPointerTy()) { fine = false; break; }
                                    if (ptrs.insert(sel).second) order.push_back(sel), expanded = true;
                                } else if (auto *l = dyn_cast<LoadInst>(u)) {
                                    if (l->getPointerOperand() != pv) { fine = false; break; }
                                    if (std::find(mem.begin(), mem.end(), l) == mem.end()) mem.push_back(l);
                                } else if (auto *st = dyn_cast<StoreInst>(u)) {
                                    if (st->getPointerOperand() != pv) { fine = false; break; }
                                    if (std::find(mem.begin(), mem.end(), st) == mem.end()) mem.push_back(st);
                                } else if (isa<IntrinsicInst>(u) && (cast<IntrinsicInst>(u)->getIntrinsicID() == Intrinsic::lifetime_start ||
                                                                     cast<IntrinsicInst>(u)->getIntrinsicID() == Intrinsic::lifetime_end)) {
                                } else { fine = false; break; }
                            }
                            if (!fine) break;
                        }
                    }
                    // Verify all PHI / Select pointer operands stay inside this alloca's pointer set and loads/stores are adaptable.
                    for (Instruction *oi : order) {
                        if (auto *p = dyn_cast<PHINode>(oi)) {
                            for (Value *iv : p->incoming_values())
                                if (!ptrs.count(iv)) { fine = false; break; }
                        } else if (auto *sel = dyn_cast<SelectInst>(oi)) {
                            if (!ptrs.count(sel->getTrueValue()) || !ptrs.count(sel->getFalseValue())) fine = false;
                        }
                        if (!fine) break;
                    }
                    for (Instruction *mi : mem) {
                        Type *vt = isa<LoadInst>(mi) ? mi->getType() : cast<StoreInst>(mi)->getValueOperand()->getType();
                        uint64_t vs = dl.getTypeAllocSize(vt);
                        if (vs == es) {
                            if (vt != elTy && !CastInst::isBitCastable(elTy, vt)) fine = false;
                        } else if (isa<LoadInst>(mi) && vs < es && es % vs == 0 && vt->isVectorTy()) {
                            auto *fvt = cast<FixedVectorType>(vt);
                            uint64_t vel = dl.getTypeAllocSize(fvt->getElementType());
                            if (!vel || es % vel != 0 ||
                                !CastInst::isBitCastable(elTy, FixedVectorType::get(fvt->getElementType(), (unsigned)(es / vel))))
                                fine = false;
                        } else {
                            fine = false;
                        }
                        if (!fine) break;
                    }
                    if (!fine || (order.empty() && mem.empty())) continue;
                    // Build byte offsets in rounds (PHIs first so cyclic GEPs resolve cleanly).
                    std::map<Value *, Value *> off;
                    std::vector<std::pair<PHINode *, PHINode *>> phis;
                    off[a] = ConstantInt::get(i64, 0);
                    for (Instruction *oi : order)
                        if (auto *p = dyn_cast<PHINode>(oi)) {
                            PHINode *op = PHINode::Create(i64, p->getNumIncomingValues(), "arr.off.phi", p->getIterator());
                            off[p] = op;
                            phis.push_back({p, op});
                        }
                    bool prog = true;
                    for (int round = 0; prog && round < 8; round++) {
                        prog = false;
                        for (Instruction *oi : order) {
                            if (off.count(oi)) continue;
                            if (auto *g = dyn_cast<GetElementPtrInst>(oi)) {
                                if (!off.count(g->getPointerOperand())) continue;
                                IRBuilder<> gb(g);
                                Value *o = off[g->getPointerOperand()];
                                Type *t = g->getSourceElementType();
                                bool first = true;
                                for (auto idx = g->idx_begin(); idx != g->idx_end(); ++idx) {
                                    Value *iv = gb.CreateSExtOrTrunc(*idx, i64);
                                    uint64_t sz;
                                    if (first) sz = dl.getTypeAllocSize(t), first = false;
                                    else if (auto *arr = dyn_cast<ArrayType>(t)) t = arr->getElementType(), sz = dl.getTypeAllocSize(t);
                                    else if (auto *vt = dyn_cast<FixedVectorType>(t)) t = vt->getElementType(), sz = dl.getTypeAllocSize(t);
                                    else { fine = false; break; }
                                    o = gb.CreateAdd(o, gb.CreateMul(iv, ConstantInt::get(i64, sz)));
                                }
                                if (!fine) break;
                                off[g] = o;
                                prog = true;
                            } else if (auto *sel = dyn_cast<SelectInst>(oi)) {
                                if (!off.count(sel->getTrueValue()) || !off.count(sel->getFalseValue())) continue;
                                IRBuilder<> sb(sel);
                                off[sel] = sb.CreateSelect(sel->getCondition(), off[sel->getTrueValue()], off[sel->getFalseValue()]);
                                prog = true;
                            }
                        }
                        if (!fine) break;
                    }
                    for (auto [p, op] : phis)
                        for (unsigned idx = 0; idx < p->getNumIncomingValues(); idx++) {
                            Value *iv = p->getIncomingValue(idx);
                            if (!off.count(iv)) { fine = false; break; }
                            op->addIncoming(off[iv], p->getIncomingBlock(idx));
                        }
                    if (!fine) {
                        for (auto [p, op] : phis) op->eraseFromParent();
                        continue;
                    }
                    std::vector<Instruction *> deadMem;
                    for (Instruction *mi : mem) {
                        Value *pv = isa<LoadInst>(mi) ? cast<LoadInst>(mi)->getPointerOperand() : cast<StoreInst>(mi)->getPointerOperand();
                        if (!off.count(pv)) continue;
                        IRBuilder<> mb(mi);
                        Value *index = mb.CreateUDiv(off[pv], ConstantInt::get(i64, es));
                        Value *np = mb.CreateGEP(at, a, {mb.getInt64(0), index});
                        if (auto *l = dyn_cast<LoadInst>(mi)) {
                            Type *vt = l->getType();
                            uint64_t vs = dl.getTypeAllocSize(vt);
                            if (vt == elTy) {
                                l->setOperand(0, np);
                            } else if (vs == es) {
                                Value *ld = mb.CreateLoad(elTy, np);
                                l->replaceAllUsesWith(mb.CreateBitCast(ld, vt));
                                deadMem.push_back(l);
                            } else {
                                auto *fvt = cast<FixedVectorType>(vt);
                                Type *vecElTy = fvt->getElementType();
                                unsigned totalEls = (unsigned)(es / dl.getTypeAllocSize(vecElTy));
                                unsigned wantEls = fvt->getNumElements();
                                Value *ld = mb.CreateLoad(elTy, np);
                                Value *bc = mb.CreateBitCast(ld, FixedVectorType::get(vecElTy, totalEls));
                                Value *rem = mb.CreateURem(off[pv], ConstantInt::get(i64, es));
                                Value *baseEl = mb.CreateUDiv(rem, ConstantInt::get(i64, dl.getTypeAllocSize(vecElTy)));
                                Value *res = PoisonValue::get(vt);
                                for (unsigned k = 0; k < wantEls; k++) {
                                    Value *el = mb.CreateExtractElement(bc, mb.CreateAdd(baseEl, mb.getInt64(k)));
                                    res = mb.CreateInsertElement(res, el, k);
                                }
                                l->replaceAllUsesWith(res);
                                deadMem.push_back(l);
                            }
                        } else {
                            auto *st = cast<StoreInst>(mi);
                            Value *val = st->getValueOperand();
                            if (val->getType() == elTy) {
                                st->setOperand(1, np);
                            } else {
                                st->setOperand(0, mb.CreateBitCast(val, elTy));
                                st->setOperand(1, np);
                            }
                        }
                    }
                    for (Instruction *dm : deadMem) dm->eraseFromParent();
                    for (auto it = order.rbegin(); it != order.rend(); ++it)
                        if (!(*it)->use_empty()) (*it)->replaceAllUsesWith(PoisonValue::get((*it)->getType()));
                    for (auto it = order.rbegin(); it != order.rend(); ++it)
                        (*it)->eraseFromParent();
                }
    // Switches on 8- and 16-bit values (the UberShader's colour-program opcodes are uchar) become switches on
    // 32 bits, zero-extended: lower-switch would otherwise make a tree of signed 8-bit compares, and Adreno's
    // compiler is not to be trusted with those.
    if (ok)
        for (Function &f : *m)
            for (BasicBlock &bb : f)
                if (auto *sw = dyn_cast<SwitchInst>(bb.getTerminator())) {
                    auto *it = dyn_cast<IntegerType>(sw->getCondition()->getType());
                    if (!it || it->getBitWidth() >= 32) continue;
                    IRBuilder<> b(sw);
                    Type *i32 = Type::getInt32Ty(ctx);
                    SwitchInst *n = b.CreateSwitch(b.CreateZExt(sw->getCondition(), i32), sw->getDefaultDest(), sw->getNumCases());
                    for (auto &c : sw->cases())
                        n->addCase(ConstantInt::get(cast<IntegerType>(i32), c.getCaseValue()->getZExtValue()), c.getCaseSuccessor());
                    sw->eraseFromParent();
                }
    // Specialize on per-draw configuration: CoreAnimation's UberShader decides everything from a small
    // FragmentShaderConfig (blend mode, colour-program opcodes, which images, how they are sampled), which
    // Metal's compiler folds at pipeline time and which Adreno otherwise has to carry through all 1 MB of the
    // shader for every pixel (~1.4 us a pixel: a full-screen draw outlives the GPU watchdog). Loads of such a
    // buffer at constant words become specialization constants (SpecId 1000 + word); the reflection says
    // "specialize BINDING WORDS" and the replay makes one pipeline per configuration.
    if (ok) {
        const char *specEnv = getenv("AIR2SPV_SPECIALIZE");
        std::string want = specEnv ? specEnv : "FragmentShaderConfig";
        int binding = -1;
        std::string argName;
        SmallVector<StringRef, 64> lines;
        StringRef(reflection).split(lines, '\n');
        for (StringRef l : lines) {
            SmallVector<StringRef, 6> w;
            l.split(w, ' ');
            if (w.size() >= 5 && w[0] == "buffer" && !want.empty() && w[3].contains(want)) {
                binding = std::stoi(w[1].str()), argName = w[4].str();
                break;
            }
        }
        unsigned words = 0, replaced = 0;
        if (binding >= 0) {
            FunctionCallee sc = m->getOrInsertFunction("_Z20__spirv_SpecConstantii", Type::getInt32Ty(ctx), Type::getInt32Ty(ctx), Type::getInt32Ty(ctx));
            auto callTo = [](Value *v, StringRef prefix) -> CallInst * {
                auto *c = dyn_cast<CallInst>(v);
                return c && c->getCalledFunction() && c->getCalledFunction()->getName().starts_with(prefix) ? c : nullptr;
            };
            auto bindingOf = [&](Value *h) -> int {
                CallInst *c = callTo(h, "llvm.spv.resource.handlefrombinding");
                auto *b = c ? dyn_cast<ConstantInt>(c->getArgOperand(1)) : nullptr;
                return b ? (int)b->getZExtValue() : -1;
            };
            int offsetsBinding = binding / 100 * 100 + 250, slot = binding % 100;
            for (Function &f : *m) {
                /* 1. the buffer's bind offset (from the offsets table) is 0 inside this shader: the replay hands the
                      words from the bind offset on as constants. Kept aside for loads at a dynamic index. */
                std::vector<LoadInst *> bases;
                for (Instruction &I : instructions(f))
                    if (auto *l = dyn_cast<LoadInst>(&I))
                        if (CallInst *g = callTo(l->getPointerOperand(), "llvm.spv.resource.getpointer"))
                            if (bindingOf(g->getArgOperand(0)) == offsetsBinding && isa<ConstantInt>(g->getArgOperand(1)) &&
                                (int)cast<ConstantInt>(g->getArgOperand(1))->getZExtValue() == slot)
                                bases.push_back(l);
                if (bases.empty()) continue;
                std::vector<std::pair<Use *, LoadInst *>> uses;
                for (LoadInst *l : bases)
                    for (Use &u : l->uses()) uses.push_back({&u, l});
                for (auto &[u, l] : uses) u->set(ConstantInt::get(l->getType(), 0));
                /* 2. fold what that made constant (add 0, C; lshr; shl; and) */
                bool changed = true;
                while (changed) {
                    changed = false;
                    for (auto it = inst_begin(f); it != inst_end(f);) {
                        Instruction *I = &*it++;
                        if (!isa<BinaryOperator>(I) && !isa<CastInst>(I) && !isa<CmpInst>(I) && !isa<SelectInst>(I)) continue;
                        if (Constant *c = ConstantFoldInstruction(I, m->getDataLayout())) {
                            I->replaceAllUsesWith(c);
                            I->eraseFromParent();
                            changed = true;
                        }
                    }
                }
                /* 3. loads at a constant word become specialization constants; any other gets the offset back */
                Value *realBase = bases[0];
                for (auto it = inst_begin(f); it != inst_end(f);) {
                    auto *l = dyn_cast<LoadInst>(&*it++);
                    if (!l) continue;
                    CallInst *g = callTo(l->getPointerOperand(), "llvm.spv.resource.getpointer");
                    if (!g || bindingOf(g->getArgOperand(0)) != binding) continue;
                    if (auto *idx = dyn_cast<ConstantInt>(g->getArgOperand(1)); idx && idx->getZExtValue() < 32 && l->getType()->isIntegerTy(32)) {
                        IRBuilder<> ib(l);
                        unsigned word = (unsigned)idx->getZExtValue();
                        l->replaceAllUsesWith(ib.CreateCall(sc, {ib.getInt32(1000 + word), ib.getInt32(0)}));
                        l->eraseFromParent();
                        words = std::max(words, word + 1), replaced++;
                    } else {
                        IRBuilder<> ib(g);
                        Value *rb = realBase;
                        if (auto *rl = dyn_cast<Instruction>(rb); rl && !rl->comesBefore(g) && rl->getParent() == g->getParent()) continue;
                        g->setArgOperand(1, ib.CreateAdd(g->getArgOperand(1), ib.CreateLShr(rb, 2)));
                    }
                }
            }
            if (replaced) reflection += "specialize " + std::to_string(binding) + " " + std::to_string(words) + "\n";
        }
        if (getenv("AIR2SPV_VERBOSE")) errs() << "air2spv: " << replaced << " loads of " << argName << " specialized (" << words << " words)\n";
    }
    // Every loop ends after AIR2SPV_LOOP_CAP (1024) trips. A GPU hang takes the whole device down (Adreno:
    // device lost), and CoreAnimation's loops are short (channels, colour-program opcodes, filter taps), so a
    // loop that runs on is an error here, not work to finish: the UberShader hung the GPU on real configs.
    if (ok) {
        const char *capEnv = getenv("AIR2SPV_LOOP_CAP");
        unsigned cap = capEnv ? (unsigned)atoi(capEnv) : 1024;
        unsigned capped = 0;
        for (Function &f : *m) {
            if (f.isDeclaration() || !cap) continue;
            DominatorTree dt(f);
            LoopInfo li(dt);
            BasicBlock *bail = nullptr;
            for (Loop *L : li.getLoopsInPreorder()) {
                BasicBlock *h = L->getHeader();
                SmallVector<BasicBlock *, 4> latches;
                L->getLoopLatches(latches);
                Type *I32t = Type::getInt32Ty(ctx);
                IRBuilder<> b(&*h->getFirstInsertionPt());
                b.SetInsertPoint(h, h->getFirstNonPHIIt());
                IRBuilder<> pb(h, h->begin());
                PHINode *cnt = pb.CreatePHI(I32t, 4, "loop.trips");
                std::map<BasicBlock *, Value *> next;
                for (BasicBlock *l : latches) {
                    auto *br = dyn_cast<BranchInst>(l->getTerminator());
                    if (!br) continue;
                    IRBuilder<> lb(br);
                    Value *n = lb.CreateAdd(cnt, ConstantInt::get(I32t, 1), "loop.next");
                    next[l] = n;
                    Value *more = lb.CreateICmpULT(n, ConstantInt::get(I32t, cap));
                    if (br->isConditional()) {
                        if (br->getSuccessor(0) == h) br->setCondition(lb.CreateAnd(br->getCondition(), more));
                        else if (br->getSuccessor(1) == h) br->setCondition(lb.CreateOr(br->getCondition(), lb.CreateNot(more)));
                    } else {
                        if (!bail) {
                            bail = BasicBlock::Create(ctx, "loop.bail", &f);
                            IRBuilder<> bb(bail);
                            if (f.getReturnType()->isVoidTy()) bb.CreateRetVoid();
                            else bb.CreateRet(PoisonValue::get(f.getReturnType()));
                        }
                        lb.CreateCondBr(more, h, bail);
                        br->eraseFromParent();
                    }
                }
                for (BasicBlock *pred : predecessors(h)) {
                    Value *in = L->contains(pred) ? (next.count(pred) ? next[pred] : ConstantInt::get(I32t, 0)) : ConstantInt::get(I32t, 0);
                    cnt->addIncoming(in, pred);
                }
                capped++;
            }
        }
        if (getenv("AIR2SPV_VERBOSE")) errs() << "air2spv: " << capped << " loops capped at " << cap << " trips\n";
    }
    std::string verr;
    raw_string_ostream vos(verr);
    if (ok && verifyModule(*m, &vos)) problems.push_back("verifier: " + verr);
    return ok && problems.empty();
}
