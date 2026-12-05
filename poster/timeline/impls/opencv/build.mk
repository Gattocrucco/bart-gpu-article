# Compiles the driver together with the core and ml sources of one release
# into a single binary, see setup-mac.sh, which passes everything:
#   make -f build.mk -j4 OUT=... OBJDIR=... SRCROOT=... SRCS="..." \
#       CXX=... CXXFLAGS="..." DRIVERFLAGS="..." LDFLAGS="..."
# SRCS are relative to SRCROOT. CXXFLAGS go to every file; DRIVERFLAGS to the
# driver only.

all: $(OUT)

objname = $(OBJDIR)/$(subst /,__,$(1)).o

define rule
$(call objname,$(1)): $(SRCROOT)/$(1) | $(OBJDIR)
	$$(CXX) $$(CXXFLAGS) -c $$< -o $$@
endef

OBJS := $(foreach s,$(SRCS),$(call objname,$(s)))
$(foreach s,$(SRCS),$(eval $(call rule,$(s))))

$(OUT): $(OBJS) $(OBJDIR)/bench.o
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

$(OBJDIR)/bench.o: $(dir $(lastword $(MAKEFILE_LIST)))bench.cpp | $(OBJDIR)
	$(CXX) $(CXXFLAGS) $(DRIVERFLAGS) -c $< -o $@

$(OBJDIR):
	mkdir -p $@
