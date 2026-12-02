#!/usr/bin/perl
# Trilith: the one Darwin-only construct in host/vm.c that no header can stand in for:
# its crash report reads the signal context as Darwin lays it out (uc_mcontext->__ss.__pc). This
# rewrites those reads to Linux's arm64 layout (uc_mcontext.pc, .regs[], .sp) into a copy at build
# time; the engine's file is untouched.
# Copyright (C) 2026 the Trilith contributors. SPDX-License-Identifier: AGPL-3.0-or-later
use strict; use warnings;
my ($in, $out) = @ARGV;
open my $fi, '<', $in or die "$in: $!"; local $/; my $s = <$fi>; close $fi;
my $n = 0;
$n += $s =~ s/uc_mcontext->__ss\.__pc/uc_mcontext.pc/g;
$n += $s =~ s/uc_mcontext->__ss\.__lr/uc_mcontext.regs[30]/g;
$n += $s =~ s/uc_mcontext->__ss\.__sp/uc_mcontext.sp/g;
$n += $s =~ s/uc_mcontext->__ss\.__fp/uc_mcontext.regs[29]/g;
$n += $s =~ s/uc_mcontext->__ss\.__x\[/uc_mcontext.regs[/g;
die "$in: no Darwin signal-context reads found; has the engine changed?\n" unless $n;
die "$in: a Darwin signal-context read is left\n" if $s =~ /__ss\./;
open my $fo, '>', $out or die "$out: $!";
print $fo "/* Generated from $in by darwin2linux.pl ($n signal-context reads rewritten). */\n#line 1 \"$in\"\n", $s;
