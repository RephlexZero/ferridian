//! SPIR-V reflection: what the engine needs to bind a compiled module without
//! stringly-typed guessing — entry points and descriptor bindings, derived
//! from the module itself.
//!
//! The engine re-reflects pack artifacts at load time, so this input is
//! untrusted (a `.spv` can be tampered with after `packc build`). Fuzzing
//! found that rspirv 0.12's decoder *panics* on several malformed-input
//! shapes (out-of-bounds slices, unknown enum operands), so reflection walks
//! the word stream itself — every read bounds-checked, every failure an
//! `Err` — and uses rspirv only for enum names. The instructions we need
//! (OpEntryPoint, OpExecutionMode, OpName, OpDecorate, OpVariable, and the
//! type instructions behind storage-image detection) are flat and simple.

use std::collections::BTreeMap;

use rspirv::spirv::{Decoration, ExecutionMode, ExecutionModel, Op, StorageClass, Word};
use serde::Serialize;

use crate::ConstantType;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ShaderReflection {
    pub entry_points: Vec<EntryPointReflection>,
    pub bindings: Vec<BindingReflection>,
    /// The module's push-constant block, if it declares one. SPIR-V allows
    /// at most one active per module in the shapes this walker recognizes —
    /// [`reflect_spirv`] errors out on a module with more than one
    /// `PushConstant`-storage-class variable rather than guessing which one
    /// wins.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub push_constants: Option<PushConstantBlockReflection>,
}

/// A module's push-constant block: total size and named members, in
/// declaration order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PushConstantBlockReflection {
    /// Best-effort size in bytes: `max(offset + type size)` over members
    /// whose type resolved (see [`PushConstantMember::ty`]). The planner
    /// (`ferridian_engine::exec`) rejects any member with an unresolved type
    /// before this size is trusted for anything (a `vk::PushConstantRange`,
    /// a host-side byte buffer), so an unresolved member contributing 0 to
    /// this estimate is never load-bearing.
    pub size: u32,
    pub members: Vec<PushConstantMember>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PushConstantMember {
    pub name: Option<String>,
    /// Byte offset within the block (`OpMemberDecorate ... Offset`).
    pub offset: u32,
    /// `None` when the member's SPIR-V type isn't one [`ConstantType`]
    /// covers (a matrix, an array, a nested struct, a non-32-bit scalar) —
    /// the planner rejects wiring such a member rather than silently
    /// dropping it.
    pub ty: Option<ConstantType>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct EntryPointReflection {
    pub name: String,
    pub stage: String,
    /// `OpExecutionMode LocalSize` — present on compute entry points, the
    /// executor derives dispatch group counts from it. `None` for graphics
    /// stages (and for `LocalSizeId`, which needs constant resolution this
    /// walker deliberately doesn't do — the planner rejects that as missing).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workgroup_size: Option<[u32; 3]>,
    /// `Location` decorations of the entry point's `Output`-class interface
    /// variables, sorted. For a fragment entry these are its color-attachment
    /// writes — the planner checks them against the pass's declared outputs.
    /// (Builtins like `SV_Position` carry no location and don't appear.)
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub output_locations: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct BindingReflection {
    pub set: u32,
    pub binding: u32,
    /// SPIR-V storage class of the bound variable ("Uniform",
    /// "UniformConstant", "StorageBuffer", …).
    pub storage_class: String,
    /// True when the variable is a storage image (`OpTypeImage` with
    /// `Sampled = 2`, e.g. Slang's `RWTexture2D`) — written by shaders, as
    /// opposed to a sampled texture. Both live in `UniformConstant`, so the
    /// storage class alone can't tell them apart.
    pub storage_image: bool,
    pub name: Option<String>,
}

const SPIRV_MAGIC: u32 = 0x0723_0203;
const HEADER_WORDS: usize = 5;

/// Parse a SPIR-V module and extract its interface. Returns a human-readable
/// message on malformed input (callers wrap it with pass context).
pub fn reflect_spirv(words: &[u32]) -> Result<ShaderReflection, String> {
    if words.len() < HEADER_WORDS {
        return Err(format!(
            "module has {} word(s); even the SPIR-V header needs {HEADER_WORDS}",
            words.len()
        ));
    }
    if words[0] != SPIRV_MAGIC {
        return Err(format!(
            "bad SPIR-V magic {:#010x} (byte-swapped or not SPIR-V)",
            words[0]
        ));
    }

    let mut names: BTreeMap<Word, String> = BTreeMap::new();
    let mut storage_classes: BTreeMap<Word, u32> = BTreeMap::new();
    let mut sets: BTreeMap<Word, u32> = BTreeMap::new();
    let mut binding_slots: BTreeMap<Word, u32> = BTreeMap::new();
    let mut locations: BTreeMap<Word, u32> = BTreeMap::new();
    // (entry point id, name, stage, interface ids) — workgroup sizes attach
    // after the walk, since OpExecutionMode references the id; the interface
    // resolves to output locations once every OpVariable has been seen.
    let mut entry_points: Vec<(Word, String, String, Vec<Word>)> = Vec::new();
    let mut workgroup_sizes: BTreeMap<Word, [u32; 3]> = BTreeMap::new();
    // Type graph for storage-image detection: variable -> pointer type ->
    // pointee type -> OpTypeImage's Sampled literal.
    let mut variable_types: BTreeMap<Word, Word> = BTreeMap::new();
    let mut pointer_pointees: BTreeMap<Word, Word> = BTreeMap::new();
    let mut image_sampled: BTreeMap<Word, u32> = BTreeMap::new();
    // Type graph for push-constant member typing: scalar/vector type
    // definitions, a struct's ordered member type ids, and each member's
    // name/byte offset by (struct type id, member index).
    let mut type_floats: BTreeMap<Word, u32> = BTreeMap::new();
    let mut type_ints: BTreeMap<Word, (u32, u32)> = BTreeMap::new();
    let mut type_vectors: BTreeMap<Word, (Word, u32)> = BTreeMap::new();
    let mut type_structs: BTreeMap<Word, Vec<Word>> = BTreeMap::new();
    let mut member_names: BTreeMap<(Word, u32), String> = BTreeMap::new();
    let mut member_offsets: BTreeMap<(Word, u32), u32> = BTreeMap::new();

    let mut offset = HEADER_WORDS;
    while offset < words.len() {
        let word_count = (words[offset] >> 16) as usize;
        let opcode = words[offset] & 0xffff;
        if word_count == 0 {
            return Err(format!("instruction at word {offset} declares zero length"));
        }
        if word_count > words.len() - offset {
            return Err(format!(
                "instruction at word {offset} declares {word_count} words but only {} remain",
                words.len() - offset
            ));
        }
        let operands = &words[offset + 1..offset + word_count];

        if opcode == Op::EntryPoint as u32 {
            // [execution model, entry point id, name string, interface ids…]
            if operands.len() < 3 {
                return Err(format!("OpEntryPoint at word {offset} is too short"));
            }
            let name = decode_string(&operands[2..])
                .ok_or_else(|| format!("OpEntryPoint at word {offset} has an unterminated name"))?;
            // The interface ids start after the name's NUL-terminated words.
            let name_words = operands[2..]
                .iter()
                .position(|word| word.to_le_bytes().contains(&0))
                .map(|index| index + 1)
                .unwrap_or(operands.len() - 2);
            entry_points.push((
                operands[1],
                name,
                enum_name(ExecutionModel::from_u32(operands[0]), operands[0]),
                operands[2 + name_words..].to_vec(),
            ));
        } else if opcode == Op::ExecutionMode as u32 {
            // [entry point id, mode, literals…] — LocalSize carries x, y, z.
            if operands.len() >= 5 && operands[1] == ExecutionMode::LocalSize as u32 {
                workgroup_sizes.insert(operands[0], [operands[2], operands[3], operands[4]]);
            }
        } else if opcode == Op::Name as u32 {
            // [target id, name string]
            if operands.len() >= 2
                && let Some(name) = decode_string(&operands[1..])
            {
                names.insert(operands[0], name);
            }
        } else if opcode == Op::Decorate as u32 {
            // [target id, decoration, extra literals…]
            if operands.len() >= 3 {
                if operands[1] == Decoration::DescriptorSet as u32 {
                    sets.insert(operands[0], operands[2]);
                } else if operands[1] == Decoration::Binding as u32 {
                    binding_slots.insert(operands[0], operands[2]);
                } else if operands[1] == Decoration::Location as u32 {
                    locations.insert(operands[0], operands[2]);
                }
            }
        } else if opcode == Op::Variable as u32 {
            // [result type, result id, storage class, (initializer)]
            if operands.len() >= 3 {
                storage_classes.insert(operands[1], operands[2]);
                variable_types.insert(operands[1], operands[0]);
            }
        } else if opcode == Op::TypePointer as u32 {
            // [result id, storage class, pointee type id]
            if operands.len() >= 3 {
                pointer_pointees.insert(operands[0], operands[2]);
            }
        } else if opcode == Op::TypeImage as u32 {
            // [result id, sampled type, dim, depth, arrayed, ms, sampled,
            // format, (access qualifier)] — Sampled = 2 means storage image.
            if operands.len() >= 8 {
                image_sampled.insert(operands[0], operands[6]);
            }
        } else if opcode == Op::TypeFloat as u32 {
            // [result id, width]
            if operands.len() >= 2 {
                type_floats.insert(operands[0], operands[1]);
            }
        } else if opcode == Op::TypeInt as u32 {
            // [result id, width, signedness]
            if operands.len() >= 3 {
                type_ints.insert(operands[0], (operands[1], operands[2]));
            }
        } else if opcode == Op::TypeVector as u32 {
            // [result id, component type, component count]
            if operands.len() >= 3 {
                type_vectors.insert(operands[0], (operands[1], operands[2]));
            }
        } else if opcode == Op::TypeStruct as u32 {
            // [result id, member 0 type, member 1 type, …]
            if !operands.is_empty() {
                type_structs.insert(operands[0], operands[1..].to_vec());
            }
        } else if opcode == Op::MemberName as u32 {
            // [struct type id, member index, name string]
            if operands.len() >= 3
                && let Some(name) = decode_string(&operands[2..])
            {
                member_names.insert((operands[0], operands[1]), name);
            }
        } else if opcode == Op::MemberDecorate as u32 {
            // [struct type id, member index, decoration, extra literals…]
            if operands.len() >= 4 && operands[2] == Decoration::Offset as u32 {
                member_offsets.insert((operands[0], operands[1]), operands[3]);
            }
        }

        offset += word_count;
    }

    let mut entry_points: Vec<EntryPointReflection> = entry_points
        .into_iter()
        .map(|(id, name, stage, interface)| {
            let mut output_locations: Vec<u32> = interface
                .iter()
                .filter(|id| storage_classes.get(id) == Some(&(StorageClass::Output as u32)))
                .filter_map(|id| locations.get(id).copied())
                .collect();
            output_locations.sort_unstable();
            EntryPointReflection {
                name,
                stage,
                workgroup_size: workgroup_sizes.get(&id).copied(),
                output_locations,
            }
        })
        .collect();
    entry_points.sort();
    let is_storage_image = |id: Word| {
        variable_types
            .get(&id)
            .and_then(|pointer| pointer_pointees.get(pointer))
            .and_then(|pointee| image_sampled.get(pointee))
            == Some(&2)
    };
    let mut bindings: Vec<BindingReflection> = binding_slots
        .iter()
        .map(|(&id, &binding)| BindingReflection {
            set: sets.get(&id).copied().unwrap_or(0),
            binding,
            storage_class: storage_classes
                .get(&id)
                .map(|&class| enum_name(StorageClass::from_u32(class), class))
                .unwrap_or_else(|| "Unknown".to_owned()),
            storage_image: is_storage_image(id),
            name: names.get(&id).cloned(),
        })
        .collect();
    bindings.sort();

    let resolve_scalar_or_vector = |type_id: Word| -> Option<ConstantType> {
        if type_floats.get(&type_id).copied() == Some(32) {
            return Some(ConstantType::F32);
        }
        if let Some(&(width, signedness)) = type_ints.get(&type_id) {
            if width != 32 {
                return None;
            }
            return Some(if signedness == 1 {
                ConstantType::I32
            } else {
                ConstantType::U32
            });
        }
        if let Some(&(component, count)) = type_vectors.get(&type_id) {
            if type_floats.get(&component).copied() != Some(32) {
                return None;
            }
            return match count {
                2 => Some(ConstantType::Vec2),
                3 => Some(ConstantType::Vec3),
                4 => Some(ConstantType::Vec4),
                _ => None,
            };
        }
        None
    };

    // Push constants carry no DescriptorSet/Binding decoration (they aren't
    // descriptors at all), so they're found by storage class alone rather
    // than through `binding_slots` above.
    let push_constant_vars: Vec<Word> = storage_classes
        .iter()
        .filter(|&(_, &class)| class == StorageClass::PushConstant as u32)
        .map(|(&id, _)| id)
        .collect();
    let push_constants = match push_constant_vars.as_slice() {
        [] => None,
        [var_id] => {
            let struct_id = variable_types
                .get(var_id)
                .and_then(|pointer| pointer_pointees.get(pointer))
                .ok_or_else(|| {
                    "push-constant variable's pointee type could not be resolved".to_owned()
                })?;
            let member_types = type_structs
                .get(struct_id)
                .ok_or_else(|| "push-constant variable's type is not a struct".to_owned())?;
            let members: Vec<PushConstantMember> = member_types
                .iter()
                .enumerate()
                .map(|(index, &member_type_id)| {
                    let index = index as u32;
                    let ty = resolve_scalar_or_vector(member_type_id);
                    PushConstantMember {
                        name: member_names.get(&(*struct_id, index)).cloned(),
                        offset: member_offsets
                            .get(&(*struct_id, index))
                            .copied()
                            .unwrap_or(0),
                        ty,
                    }
                })
                .collect();
            let size = members
                .iter()
                .map(|member| member.offset + member.ty.map(ConstantType::size).unwrap_or(0))
                .max()
                .unwrap_or(0);
            Some(PushConstantBlockReflection { size, members })
        }
        _ => {
            return Err(format!(
                "module declares {} push-constant variables; only one push-constant block is supported",
                push_constant_vars.len()
            ));
        }
    };

    Ok(ShaderReflection {
        entry_points,
        bindings,
        push_constants,
    })
}

/// A SPIR-V literal string: NUL-terminated UTF-8 packed little-endian into
/// words. `None` when the terminator is missing (malformed instruction) —
/// invalid UTF-8 degrades lossily rather than failing, names are advisory.
fn decode_string(operands: &[u32]) -> Option<String> {
    let mut bytes = Vec::with_capacity(operands.len() * 4);
    for word in operands {
        for byte in word.to_le_bytes() {
            if byte == 0 {
                return Some(String::from_utf8_lossy(&bytes).into_owned());
            }
            bytes.push(byte);
        }
    }
    None
}

/// Debug-format a known enum value, or show the raw number for values this
/// rspirv doesn't know (future SPIR-V versions are not parse failures).
fn enum_name<E: std::fmt::Debug>(known: Option<E>, raw: u32) -> String {
    match known {
        Some(value) => format!("{value:?}"),
        None => format!("Unknown({raw})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Assemble one instruction: length+opcode word, then operands.
    fn inst(opcode: Op, operands: &[u32]) -> Vec<u32> {
        let mut words = vec![(((operands.len() + 1) as u32) << 16) | opcode as u32];
        words.extend_from_slice(operands);
        words
    }

    /// A SPIR-V literal string: NUL-terminated UTF-8 packed into words.
    fn string_words(text: &str) -> Vec<u32> {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("4-byte chunk")))
            .collect()
    }

    fn module(instructions: &[Vec<u32>]) -> Vec<u32> {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, 0, 100, 0];
        for instruction in instructions {
            words.extend_from_slice(instruction);
        }
        words
    }

    /// A minimal compute module: `cs_main` with `LocalSize 8 8 1` writing a
    /// storage image (`RWTexture2D`-shaped: OpTypeImage with Sampled = 2)
    /// named "fog" at binding 2, plus a combined-sampler binding at 0.
    fn compute_module() -> Vec<u32> {
        let mut entry = vec![ExecutionModel::GLCompute as u32, 1];
        entry.extend(string_words("cs_main"));
        let mut fog_name = vec![12];
        fog_name.extend(string_words("fog"));
        let mut depth_name = vec![22];
        depth_name.extend(string_words("game_depth"));
        module(&[
            inst(Op::EntryPoint, &entry),
            inst(
                Op::ExecutionMode,
                &[1, ExecutionMode::LocalSize as u32, 8, 8, 1],
            ),
            inst(Op::Name, &fog_name),
            inst(Op::Name, &depth_name),
            inst(Op::Decorate, &[12, Decoration::DescriptorSet as u32, 0]),
            inst(Op::Decorate, &[12, Decoration::Binding as u32, 2]),
            inst(Op::Decorate, &[22, Decoration::DescriptorSet as u32, 0]),
            inst(Op::Decorate, &[22, Decoration::Binding as u32, 0]),
            // %10 = storage image type (Sampled = 2); %11 = pointer; %12 = var.
            inst(Op::TypeImage, &[10, 9, 1, 0, 0, 0, 2, 0]),
            inst(
                Op::TypePointer,
                &[11, StorageClass::UniformConstant as u32, 10],
            ),
            inst(
                Op::Variable,
                &[11, 12, StorageClass::UniformConstant as u32],
            ),
            // %20 = sampled image type (Sampled = 1) wrapped in
            // OpTypeSampledImage %21; %23 = pointer; %22 = var.
            inst(Op::TypeImage, &[20, 9, 1, 0, 0, 0, 1, 0]),
            inst(Op::TypeSampledImage, &[21, 20]),
            inst(
                Op::TypePointer,
                &[23, StorageClass::UniformConstant as u32, 21],
            ),
            inst(
                Op::Variable,
                &[23, 22, StorageClass::UniformConstant as u32],
            ),
        ])
    }

    /// A push-constant block `{ float strength; float3 tint; }` at binding-free
    /// storage class `PushConstant`: `strength` at offset 0, `tint` (a
    /// `float3`) at offset 16 (the alignment a real compiler would use — the
    /// walker trusts the reflected `Offset`, never assumes packing).
    fn push_constant_module() -> Vec<u32> {
        let mut strength_name = vec![31, 0];
        strength_name.extend(string_words("strength"));
        let mut tint_name = vec![31, 1];
        tint_name.extend(string_words("tint"));
        module(&[
            // %30 = f32, %33 = float3, %31 = struct { f32, float3 }.
            inst(Op::TypeFloat, &[30, 32]),
            inst(Op::TypeVector, &[33, 30, 3]),
            inst(Op::TypeStruct, &[31, 30, 33]),
            inst(
                Op::TypePointer,
                &[32, StorageClass::PushConstant as u32, 31],
            ),
            inst(Op::Variable, &[32, 34, StorageClass::PushConstant as u32]),
            inst(Op::MemberName, &strength_name),
            inst(Op::MemberName, &tint_name),
            inst(Op::MemberDecorate, &[31, 0, Decoration::Offset as u32, 0]),
            inst(Op::MemberDecorate, &[31, 1, Decoration::Offset as u32, 16]),
        ])
    }

    #[test]
    fn reflects_push_constant_members_and_offsets() {
        let reflection = reflect_spirv(&push_constant_module()).expect("synthetic module reflects");
        let block = reflection
            .push_constants
            .expect("module declares a push-constant block");
        assert_eq!(block.size, 28); // tint's offset (16) + its size (12)
        assert_eq!(
            block.members,
            vec![
                PushConstantMember {
                    name: Some("strength".to_owned()),
                    offset: 0,
                    ty: Some(ConstantType::F32),
                },
                PushConstantMember {
                    name: Some("tint".to_owned()),
                    offset: 16,
                    ty: Some(ConstantType::Vec3),
                },
            ]
        );
    }

    #[test]
    fn a_module_with_no_push_constant_reflects_none() {
        let reflection = reflect_spirv(&compute_module()).expect("module reflects");
        assert_eq!(reflection.push_constants, None);
    }

    #[test]
    fn rejects_more_than_one_push_constant_block() {
        let mut words = push_constant_module();
        // A second, distinct push-constant variable of the same struct type.
        words.extend(inst(
            Op::Variable,
            &[32, 35, StorageClass::PushConstant as u32],
        ));
        assert!(reflect_spirv(&words).is_err());
    }

    #[test]
    fn an_unsupported_member_type_reflects_as_none() {
        // A push-constant block whose one member is an int64 (width 64) —
        // not one of the 32-bit types this walker resolves.
        let mut name = vec![31, 0];
        name.extend(string_words("odd"));
        let words = module(&[
            inst(Op::TypeInt, &[30, 64, 1]),
            inst(Op::TypeStruct, &[31, 30]),
            inst(
                Op::TypePointer,
                &[32, StorageClass::PushConstant as u32, 31],
            ),
            inst(Op::Variable, &[32, 34, StorageClass::PushConstant as u32]),
            inst(Op::MemberName, &name),
            inst(Op::MemberDecorate, &[31, 0, Decoration::Offset as u32, 0]),
        ]);
        let reflection = reflect_spirv(&words).expect("module reflects");
        let block = reflection.push_constants.expect("block present");
        assert_eq!(block.members[0].ty, None);
    }

    #[test]
    fn reflects_compute_workgroup_size_and_storage_images() {
        let reflection = reflect_spirv(&compute_module()).expect("synthetic module reflects");
        assert_eq!(
            reflection.entry_points,
            vec![EntryPointReflection {
                name: "cs_main".to_owned(),
                stage: "GLCompute".to_owned(),
                workgroup_size: Some([8, 8, 1]),
                output_locations: vec![],
            }]
        );
        assert_eq!(
            reflection.bindings,
            vec![
                BindingReflection {
                    set: 0,
                    binding: 0,
                    storage_class: "UniformConstant".to_owned(),
                    storage_image: false,
                    name: Some("game_depth".to_owned()),
                },
                BindingReflection {
                    set: 0,
                    binding: 2,
                    storage_class: "UniformConstant".to_owned(),
                    storage_image: true,
                    name: Some("fog".to_owned()),
                },
            ]
        );
    }

    #[test]
    fn graphics_entry_points_have_no_workgroup_size() {
        let mut entry = vec![ExecutionModel::Fragment as u32, 1];
        entry.extend(string_words("fs_main"));
        let reflection =
            reflect_spirv(&module(&[inst(Op::EntryPoint, &entry)])).expect("module reflects");
        assert_eq!(reflection.entry_points.len(), 1);
        assert_eq!(reflection.entry_points[0].workgroup_size, None);
    }

    /// A fragment entry writing two color outputs (locations 1 and 0, listed
    /// out of order) plus a location-decorated *input* and the un-located
    /// position builtin — only the outputs' locations must surface, sorted.
    #[test]
    fn reflects_fragment_output_locations() {
        let mut entry = vec![ExecutionModel::Fragment as u32, 1];
        entry.extend(string_words("fs_main"));
        // Interface: %30 input, %31/%32 outputs, %33 builtin-like (no
        // location decoration).
        entry.extend([30, 31, 32, 33]);
        let reflection = reflect_spirv(&module(&[
            inst(Op::EntryPoint, &entry),
            inst(Op::Decorate, &[30, Decoration::Location as u32, 0]),
            inst(Op::Decorate, &[31, Decoration::Location as u32, 1]),
            inst(Op::Decorate, &[32, Decoration::Location as u32, 0]),
            inst(Op::Variable, &[9, 30, StorageClass::Input as u32]),
            inst(Op::Variable, &[9, 31, StorageClass::Output as u32]),
            inst(Op::Variable, &[9, 32, StorageClass::Output as u32]),
            inst(Op::Variable, &[9, 33, StorageClass::Output as u32]),
        ]))
        .expect("module reflects");
        assert_eq!(reflection.entry_points[0].output_locations, vec![0, 1]);
    }

    #[test]
    fn decodes_terminated_strings() {
        // "uv" + NUL padding in one word.
        let word = u32::from_le_bytes([b'u', b'v', 0, 0]);
        assert_eq!(decode_string(&[word]).as_deref(), Some("uv"));
    }

    #[test]
    fn unterminated_string_is_none() {
        let word = u32::from_le_bytes([b'a', b'b', b'c', b'd']);
        assert_eq!(decode_string(&[word]), None);
    }
}
