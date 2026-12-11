project('_phd_mi_noso_nosp_nosym',
        ['c', 'fortran'],
        version : '0.1',
        meson_version: '>= 1.1.0',
        default_options : [
                            'warning_level=1',
                            'buildtype=release'
                          ])
fc = meson.get_compiler('fortran')
cc = meson.get_compiler('c')

add_project_arguments(
  cc.get_supported_arguments( '-fno-strict-aliasing'), language : 'c'
)

py = import('python').find_installation('''/usr/bin/python3''', pure: false)
py_dep = py.dependency()

incdir_numpy = run_command(py,
  ['-c', 'import os; os.chdir(".."); import numpy; print(numpy.get_include())'],
  check : true
).stdout().strip()

incdir_f2py = run_command(py,
    ['-c', 'import os; os.chdir(".."); import numpy.f2py; print(numpy.f2py.get_include())'],
    check : true
).stdout().strip()

inc_np = include_directories(incdir_numpy)
np_dep = declare_dependency(include_directories: inc_np)

incdir_f2py = incdir_numpy / '..' / '..' / 'f2py' / 'src'
inc_f2py = include_directories(incdir_f2py)
fortranobject_c = incdir_f2py / 'fortranobject.c'

inc_np = include_directories(incdir_numpy, incdir_f2py)
# gh-25000
quadmath_dep = fc.find_library('quadmath', required: false)

lapack = declare_dependency(link_args : ['-llapack'])
gomp = declare_dependency(link_args : ['-lgomp'])


py.extension_module('_phd_mi_noso_nosp_nosym',
                     [
                     '''main.f''',
                     '''_phd_mi_noso_nosp_nosymmodule.c''',
                     '''_phd_mi_noso_nosp_nosym-f2pywrappers.f''',
                     fortranobject_c
                     ],
                     include_directories: [
                     inc_np,
                     '''./build''',
                     ],
                     objects: [
                     '''./build/memalloc/dim_mod.o''',
                     '''./build/memalloc/modules.o''',
                     '''./build/memalloc/allocation.o''',
                     '''./build/cluster_gen/amas.o''',
                     '''./build/cluster_gen/base.o''',
                     '''./build/cluster_gen/centre.o''',
                     '''./build/cluster_gen/chbase.o''',
                     '''./build/cluster_gen/chnot.o''',
                     '''./build/cluster_gen/invmat.o''',
                     '''./build/cluster_gen/mulmat.o''',
                     '''./build/cluster_gen/numat.o''',
                     '''./build/cluster_gen/rela.o''',
                     '''./build/cluster_gen/rotbas.o''',
                     '''./build/cluster_gen/rzb110.o''',
                     '''./build/cluster_gen/test.o''',
                     '''./build/cluster_gen/test1.o''',
                     '''./build/common_sub/arcsin.o''',
                     '''./build/common_sub/atdata.o''',
                     '''./build/common_sub/auger_mult.o''',
                     '''./build/common_sub/besphe.o''',
                     '''./build/common_sub/besphe2.o''',
                     '''./build/common_sub/check_vib.o''',
                     '''./build/common_sub/diran.o''',
                     '''./build/common_sub/djmn.o''',
                     '''./build/common_sub/djmn2.o''',
                     '''./build/common_sub/emett.o''',
                     '''./build/common_sub/euler.o''',
                     '''./build/common_sub/gaunt.o''',
                     '''./build/common_sub/gaunt2.o''',
                     '''./build/common_sub/harsph.o''',
                     '''./build/common_sub/harsph2.o''',
                     '''./build/common_sub/harsph3.o''',
                     '''./build/common_sub/headers.o''',
                     '''./build/common_sub/ig.o''',
                     '''./build/common_sub/locate.o''',
                     '''./build/common_sub/lpm.o''',
                     '''./build/common_sub/misc.o''',
                     '''./build/common_sub/n_j.o''',
                     '''./build/common_sub/ordre.o''',
                     '''./build/common_sub/ordre2.o''',
                     '''./build/common_sub/plm.o''',
                     '''./build/common_sub/polhan.o''',
                     '''./build/common_sub/polleg.o''',
                     '''./build/common_sub/prscal.o''',
                     '''./build/common_sub/prvect.o''',
                     '''./build/common_sub/read_data.o''',
                     '''./build/common_sub/refrac.o''',
                     '''./build/common_sub/sig2.o''',
                     '''./build/common_sub/sixj_in.o''',
                     '''./build/common_sub/sph_har.o''',
                     '''./build/common_sub/sph_har2.o''',
                     '''./build/common_sub/stop_ext.o''',
                     '''./build/common_sub/stop_treat.o''',
                     '''./build/common_sub/sup_zeros.o''',
                     '''./build/common_sub/sym_clus.o''',
                     '''./build/common_sub/uj_sq.o''',
                     '''./build/renormalization/renormalization.o''',
                     '''./build/phd_mi_noso_nosp_nosym/axb_mat_ms_la.o''',
                     '''./build/phd_mi_noso_nosp_nosym/coumat.o''',
                     '''./build/phd_mi_noso_nosp_nosym/dwsph.o''',
                     '''./build/phd_mi_noso_nosp_nosym/facdif.o''',
                     '''./build/phd_mi_noso_nosp_nosym/facdif1.o''',
                     '''./build/phd_mi_noso_nosp_nosym/main_phd_ns_mi.o''',
                     '''./build/phd_mi_noso_nosp_nosym/phddif_mi.o''',
                     '''./build/phd_mi_noso_nosp_nosym/plotfd.o''',
                     '''./build/phd_mi_noso_nosp_nosym/treat_phd.o''',
                     '''./build/phd_mi_noso_nosp_nosym/weight_sum.o''',
                     ],
                     dependencies : [
                     py_dep,
                     quadmath_dep,

                     lapack,
                                          gomp,

                     ],
                     fortran_args: ['-fopenmp'],
                     install : true)
