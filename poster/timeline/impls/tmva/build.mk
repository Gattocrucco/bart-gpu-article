# Compiles the driver together with the tmva sources of one ROOT 5 release
# into a single binary, linked with the libraries of the current ROOT (but
# never its libTMVA); see setup-mac.sh, which passes everything:
#   make -f build.mk -j4 OUT=... OBJDIR=... SRCROOT=... SRCS="..." \
#       CXX=... CXXFLAGS="..." DRIVERFLAGS="..." LDFLAGS="..."
# SRCS are relative to SRCROOT. CXXFLAGS go to every file; DRIVERFLAGS to the
# driver only. Each object gets a dependency file (-MMD), which setup-mac.sh
# reads to check which headers were used.

all: $(OUT)

objname = $(OBJDIR)/$(basename $(notdir $(1))).o

define rule
$(call objname,$(1)): $(SRCROOT)/$(1) | $(OBJDIR)
	$$(CXX) $$(CXXFLAGS) -MMD -c $$< -o $$@
endef

OBJS := $(foreach s,$(SRCS),$(call objname,$(s)))
$(foreach s,$(SRCS),$(eval $(call rule,$(s))))

$(OUT): $(OBJS) $(OBJDIR)/bench.o
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

$(OBJDIR)/bench.o: $(dir $(lastword $(MAKEFILE_LIST)))bench.cxx | $(OBJDIR)
	$(CXX) $(CXXFLAGS) $(DRIVERFLAGS) -MMD -c $< -o $@

objs: $(OBJS)

$(OBJDIR):
	mkdir -p $@
