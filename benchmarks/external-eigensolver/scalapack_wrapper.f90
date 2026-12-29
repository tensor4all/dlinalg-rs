! C-callable wrapper around ScaLAPACK's P?SYEVD/P?SYGVX/P?HEEVD/P?HEGVX.
!
! The wrapper keeps the BLACS context, descriptors and workspace in module
! state. It is compiled only by build.sh into the external prefix; the normal
! workspace build never compiles or links it.
module scalapack_wrapper_mod
  use iso_c_binding
  implicit none

  integer, save :: ictxt = -1
  integer, save :: myrow_s = 0, mycol_s = 0, nprow_s = 0, npcol_s = 0
  integer, save :: n_s = 0, block_s = 0, ld_s = 0, local_cols_s = 0
  integer, save :: scalar_s = 0, generalized_s = 0
  integer, save :: lwork_s = 0, liwork_s = 0, lrwork_s = 0
  integer, save :: desc_a(9), desc_b(9)

  real(c_double), allocatable, save :: work_d(:), rwork_d(:)
  real(c_float), allocatable, save :: work_s(:), rwork_s(:)
  complex(c_double_complex), allocatable, save :: work_z(:)
  complex(c_float_complex), allocatable, save :: work_c(:)
  real(c_double), allocatable, save :: rwork_z(:)
  real(c_float), allocatable, save :: rwork_c(:)
  integer(c_int), allocatable, save :: iwork(:)
  integer, allocatable, save :: ifail(:), iclustr(:)
  real(c_double), allocatable, save :: gap_d(:)
  real(c_float), allocatable, save :: gap_s(:)

  external :: blacs_pinfo, blacs_get, blacs_gridinit, blacs_gridinfo, blacs_gridexit
  external :: descinit
  external :: pdsyevd, pdsygvx, pssyevd, pssygvx
  external :: pzheevd, pzhegvx, pcheevd, pchegvx

contains

  subroutine scalapack_grid_init(nprow, npcol, myrow, mycol) &
      bind(C, name="scalapack_grid_init")
    integer(c_int), intent(in), value :: nprow, npcol
    integer(c_int), intent(out) :: myrow, mycol
    integer :: iam, nprocs, nprow_l, npcol_l, myrow_l, mycol_l

    call blacs_pinfo(iam, nprocs)
    call blacs_get(-1, 0, ictxt)
    nprow_l = int(nprow)
    npcol_l = int(npcol)
    call blacs_gridinit(ictxt, 'Row-major', nprow_l, npcol_l)
    call blacs_gridinfo(ictxt, nprow_l, npcol_l, myrow_l, mycol_l)
    nprow_s = nprow_l
    npcol_s = npcol_l
    myrow_s = myrow_l
    mycol_s = mycol_l
    myrow = int(myrow_l, c_int)
    mycol = int(mycol_l, c_int)
  end subroutine scalapack_grid_init

  subroutine scalapack_local_shape(n, block, local_rows, local_cols) &
      bind(C, name="scalapack_local_shape")
    integer(c_int), intent(in), value :: n, block
    integer(c_int), intent(out) :: local_rows, local_cols
    integer, external :: numroc
    local_rows = int(numroc(int(n), int(block), myrow_s, 0, nprow_s), c_int)
    local_cols = int(numroc(int(n), int(block), mycol_s, 0, npcol_s), c_int)
  end subroutine scalapack_local_shape

  subroutine scalapack_setup(scalar, generalized, n, block, ld, a_ptr, b_ptr, &
                             z_ptr, w_ptr, info) bind(C, name="scalapack_setup")
    integer(c_int), intent(in), value :: scalar, generalized, n, block, ld
    type(c_ptr), value :: a_ptr, b_ptr, z_ptr, w_ptr
    integer(c_int), intent(out) :: info
    integer :: n_l, block_l, ld_l, iinfo
    real(c_double), pointer :: a_d(:, :), b_d(:, :), z_d(:, :), w_d(:)
    real(c_float), pointer :: a_s(:, :), b_s(:, :), z_s(:, :), w_s(:)
    complex(c_double_complex), pointer :: a_z(:, :), b_z(:, :), z_z(:, :)
    complex(c_float_complex), pointer :: a_c(:, :), b_c(:, :), z_c(:, :)
    real(c_double) :: work_q_d(1), rwork_q_z(1)
    real(c_float) :: work_q_s(1), rwork_q_c(1)
    complex(c_double_complex) :: work_q_z(1)
    complex(c_float_complex) :: work_q_c(1)
    integer(c_int) :: iwork_q(1)
    integer :: m_q, nz_q
    integer, external :: numroc

    scalar_s = int(scalar)
    generalized_s = int(generalized)
    n_l = int(n)
    block_l = int(block)
    ld_l = int(ld)
    n_s = n_l
    block_s = block_l
    ld_s = ld_l
    local_cols_s = numroc(n_l, block_l, mycol_s, 0, npcol_s)

    call descinit(desc_a, n_l, n_l, block_l, block_l, 0, 0, ictxt, ld_l, iinfo)
    if (iinfo /= 0) then
      info = int(iinfo, c_int)
      return
    end if
    call descinit(desc_b, n_l, n_l, block_l, block_l, 0, 0, ictxt, ld_l, iinfo)
    if (iinfo /= 0) then
      info = int(iinfo, c_int)
      return
    end if

    if (allocated(work_d)) deallocate(work_d)
    if (allocated(work_s)) deallocate(work_s)
    if (allocated(work_z)) deallocate(work_z)
    if (allocated(work_c)) deallocate(work_c)
    if (allocated(rwork_d)) deallocate(rwork_d)
    if (allocated(rwork_s)) deallocate(rwork_s)
    if (allocated(rwork_z)) deallocate(rwork_z)
    if (allocated(rwork_c)) deallocate(rwork_c)
    if (allocated(iwork)) deallocate(iwork)
    if (allocated(ifail)) deallocate(ifail)
    if (allocated(iclustr)) deallocate(iclustr)
    if (allocated(gap_d)) deallocate(gap_d)
    if (allocated(gap_s)) deallocate(gap_s)
    allocate(ifail(max(n_s, 1)))
    allocate(iclustr(max(2 * nprow_s * npcol_s, 1)))
    allocate(gap_d(max(nprow_s * npcol_s, 1)))
    allocate(gap_s(max(nprow_s * npcol_s, 1)))

    work_q_d = 0.0_c_double
    rwork_q_z = 0.0_c_double
    work_q_s = 0.0_c_float
    rwork_q_c = 0.0_c_float
    work_q_z = (0.0_c_double, 0.0_c_double)
    work_q_c = (0.0_c_float, 0.0_c_float)
    iwork_q = 0

    select case (scalar_s)
    case (0) ! f64
      call c_f_pointer(a_ptr, a_d, [ld_s, local_cols_s])
      call c_f_pointer(b_ptr, b_d, [ld_s, local_cols_s])
      call c_f_pointer(z_ptr, z_d, [ld_s, local_cols_s])
      call c_f_pointer(w_ptr, w_d, [n_s])
      if (generalized_s /= 0) then
        call pdsygvx(1, 'V', 'A', 'L', n_s, a_d, 1, 1, desc_a, b_d, 1, 1, &
                     desc_b, 0.0_c_double, 0.0_c_double, 0, 0, 0.0_c_double, &
                     m_q, nz_q, w_d, -1.0_c_double, z_d, 1, 1, desc_a, &
                     work_q_d, -1, iwork_q, -1, ifail, iclustr, gap_d, iinfo)
      else
        call pdsyevd('V', 'L', n_s, a_d, 1, 1, desc_a, w_d, z_d, 1, 1, desc_a, &
                     work_q_d, -1, iwork_q, -1, iinfo)
      end if
      if (iinfo /= 0) then
        info = int(iinfo, c_int)
        return
      end if
      lwork_s = max(int(work_q_d(1)), 1) + 16
      liwork_s = max(int(iwork_q(1)), 1) + 16
      lrwork_s = 0
      allocate(work_d(lwork_s))
      allocate(iwork(liwork_s))
    case (1) ! f32
      call c_f_pointer(a_ptr, a_s, [ld_s, local_cols_s])
      call c_f_pointer(b_ptr, b_s, [ld_s, local_cols_s])
      call c_f_pointer(z_ptr, z_s, [ld_s, local_cols_s])
      call c_f_pointer(w_ptr, w_s, [n_s])
      if (generalized_s /= 0) then
        call pssygvx(1, 'V', 'A', 'L', n_s, a_s, 1, 1, desc_a, b_s, 1, 1, &
                     desc_b, 0.0_c_float, 0.0_c_float, 0, 0, 0.0_c_float, &
                     m_q, nz_q, w_s, -1.0_c_float, z_s, 1, 1, desc_a, &
                     work_q_s, -1, iwork_q, -1, ifail, iclustr, gap_s, iinfo)
      else
        call pssyevd('V', 'L', n_s, a_s, 1, 1, desc_a, w_s, z_s, 1, 1, desc_a, &
                     work_q_s, -1, iwork_q, -1, iinfo)
      end if
      if (iinfo /= 0) then
        info = int(iinfo, c_int)
        return
      end if
      lwork_s = max(ceiling(dble(work_q_s(1))), 1)
      lwork_s = lwork_s + max(16, lwork_s / 1000)
      liwork_s = max(int(iwork_q(1)), 1) + 16
      lrwork_s = 0
      allocate(work_s(lwork_s))
      allocate(iwork(liwork_s))
    case (2) ! c64
      call c_f_pointer(a_ptr, a_z, [ld_s, local_cols_s])
      call c_f_pointer(b_ptr, b_z, [ld_s, local_cols_s])
      call c_f_pointer(z_ptr, z_z, [ld_s, local_cols_s])
      call c_f_pointer(w_ptr, w_d, [n_s])
      if (generalized_s /= 0) then
        call pzhegvx(1, 'V', 'A', 'L', n_s, a_z, 1, 1, desc_a, b_z, 1, 1, &
                     desc_b, 0.0_c_double, 0.0_c_double, 0, 0, 0.0_c_double, &
                     m_q, nz_q, w_d, -1.0_c_double, z_z, 1, 1, desc_a, &
                     work_q_z, -1, rwork_q_z, -1, iwork_q, -1, ifail, &
                     iclustr, gap_d, iinfo)
      else
        call pzheevd('V', 'L', n_s, a_z, 1, 1, desc_a, w_d, z_z, 1, 1, desc_a, &
                     work_q_z, -1, rwork_q_z, -1, iwork_q, -1, iinfo)
      end if
      if (iinfo /= 0) then
        info = int(iinfo, c_int)
        return
      end if
      lwork_s = max(int(dble(work_q_z(1))), 1) + 16
      lrwork_s = max(int(rwork_q_z(1)), 1) + 16
      liwork_s = max(int(iwork_q(1)), 1) + 16
      allocate(work_z(lwork_s))
      allocate(rwork_z(lrwork_s))
      allocate(iwork(liwork_s))
    case (3) ! c32
      call c_f_pointer(a_ptr, a_c, [ld_s, local_cols_s])
      call c_f_pointer(b_ptr, b_c, [ld_s, local_cols_s])
      call c_f_pointer(z_ptr, z_c, [ld_s, local_cols_s])
      call c_f_pointer(w_ptr, w_s, [n_s])
      if (generalized_s /= 0) then
        call pchegvx(1, 'V', 'A', 'L', n_s, a_c, 1, 1, desc_a, b_c, 1, 1, &
                     desc_b, 0.0_c_float, 0.0_c_float, 0, 0, 0.0_c_float, &
                     m_q, nz_q, w_s, -1.0_c_float, z_c, 1, 1, desc_a, &
                     work_q_c, -1, rwork_q_c, -1, iwork_q, -1, ifail, &
                     iclustr, gap_s, iinfo)
      else
        call pcheevd('V', 'L', n_s, a_c, 1, 1, desc_a, w_s, z_c, 1, 1, desc_a, &
                     work_q_c, -1, rwork_q_c, -1, iwork_q, -1, iinfo)
      end if
      if (iinfo /= 0) then
        info = int(iinfo, c_int)
        return
      end if
      lwork_s = max(ceiling(dble(real(work_q_c(1)))), 1)
      lwork_s = lwork_s + max(16, lwork_s / 1000)
      lrwork_s = max(ceiling(dble(rwork_q_c(1))), 1)
      lrwork_s = lrwork_s + max(16, lrwork_s / 1000)
      liwork_s = max(int(iwork_q(1)), 1) + 16
      allocate(work_c(lwork_s))
      allocate(rwork_c(lrwork_s))
      allocate(iwork(liwork_s))
    case default
      info = -1
      return
    end select
    info = 0
  end subroutine scalapack_setup

  subroutine scalapack_solve_f64(a_ptr, b_ptr, z_ptr, w_ptr, info) &
      bind(C, name="scalapack_solve_f64")
    type(c_ptr), value :: a_ptr, b_ptr, z_ptr, w_ptr
    integer(c_int), intent(out) :: info
    real(c_double), pointer :: a(:, :), b(:, :), z(:, :), w(:)
    integer :: iinfo, m_q, nz_q
    call c_f_pointer(a_ptr, a, [ld_s, local_cols_s])
    call c_f_pointer(b_ptr, b, [ld_s, local_cols_s])
    call c_f_pointer(z_ptr, z, [ld_s, local_cols_s])
    call c_f_pointer(w_ptr, w, [n_s])
    if (generalized_s /= 0) then
      call pdsygvx(1, 'V', 'A', 'L', n_s, a, 1, 1, desc_a, b, 1, 1, desc_b, &
                   0.0_c_double, 0.0_c_double, 0, 0, 0.0_c_double, m_q, nz_q, &
                   w, -1.0_c_double, z, 1, 1, desc_a, work_d, lwork_s, iwork, &
                   liwork_s, ifail, iclustr, gap_d, iinfo)
    else
      call pdsyevd('V', 'L', n_s, a, 1, 1, desc_a, w, z, 1, 1, desc_a, &
                   work_d, lwork_s, iwork, liwork_s, iinfo)
    end if
    info = int(iinfo, c_int)
  end subroutine scalapack_solve_f64

  subroutine scalapack_solve_f32(a_ptr, b_ptr, z_ptr, w_ptr, info) &
      bind(C, name="scalapack_solve_f32")
    type(c_ptr), value :: a_ptr, b_ptr, z_ptr, w_ptr
    integer(c_int), intent(out) :: info
    real(c_float), pointer :: a(:, :), b(:, :), z(:, :), w(:)
    integer :: iinfo, m_q, nz_q
    call c_f_pointer(a_ptr, a, [ld_s, local_cols_s])
    call c_f_pointer(b_ptr, b, [ld_s, local_cols_s])
    call c_f_pointer(z_ptr, z, [ld_s, local_cols_s])
    call c_f_pointer(w_ptr, w, [n_s])
    if (generalized_s /= 0) then
      call pssygvx(1, 'V', 'A', 'L', n_s, a, 1, 1, desc_a, b, 1, 1, desc_b, &
                   0.0_c_float, 0.0_c_float, 0, 0, 0.0_c_float, m_q, nz_q, &
                   w, -1.0_c_float, z, 1, 1, desc_a, work_s, lwork_s, iwork, &
                   liwork_s, ifail, iclustr, gap_s, iinfo)
    else
      call pssyevd('V', 'L', n_s, a, 1, 1, desc_a, w, z, 1, 1, desc_a, &
                   work_s, lwork_s, iwork, liwork_s, iinfo)
    end if
    info = int(iinfo, c_int)
  end subroutine scalapack_solve_f32

  subroutine scalapack_solve_c64(a_ptr, b_ptr, z_ptr, w_ptr, info) &
      bind(C, name="scalapack_solve_c64")
    type(c_ptr), value :: a_ptr, b_ptr, z_ptr, w_ptr
    integer(c_int), intent(out) :: info
    complex(c_double_complex), pointer :: a(:, :), b(:, :), z(:, :)
    real(c_double), pointer :: w(:)
    integer :: iinfo, m_q, nz_q
    call c_f_pointer(a_ptr, a, [ld_s, local_cols_s])
    call c_f_pointer(b_ptr, b, [ld_s, local_cols_s])
    call c_f_pointer(z_ptr, z, [ld_s, local_cols_s])
    call c_f_pointer(w_ptr, w, [n_s])
    if (generalized_s /= 0) then
      call pzhegvx(1, 'V', 'A', 'L', n_s, a, 1, 1, desc_a, b, 1, 1, desc_b, &
                   0.0_c_double, 0.0_c_double, 0, 0, 0.0_c_double, m_q, nz_q, &
                   w, -1.0_c_double, z, 1, 1, desc_a, work_z, lwork_s, rwork_z, &
                   lrwork_s, iwork, liwork_s, ifail, iclustr, gap_d, iinfo)
    else
      call pzheevd('V', 'L', n_s, a, 1, 1, desc_a, w, z, 1, 1, desc_a, &
                   work_z, lwork_s, rwork_z, lrwork_s, iwork, liwork_s, iinfo)
    end if
    info = int(iinfo, c_int)
  end subroutine scalapack_solve_c64

  subroutine scalapack_solve_c32(a_ptr, b_ptr, z_ptr, w_ptr, info) &
      bind(C, name="scalapack_solve_c32")
    type(c_ptr), value :: a_ptr, b_ptr, z_ptr, w_ptr
    integer(c_int), intent(out) :: info
    complex(c_float_complex), pointer :: a(:, :), b(:, :), z(:, :)
    real(c_float), pointer :: w(:)
    integer :: iinfo, m_q, nz_q
    call c_f_pointer(a_ptr, a, [ld_s, local_cols_s])
    call c_f_pointer(b_ptr, b, [ld_s, local_cols_s])
    call c_f_pointer(z_ptr, z, [ld_s, local_cols_s])
    call c_f_pointer(w_ptr, w, [n_s])
    if (generalized_s /= 0) then
      call pchegvx(1, 'V', 'A', 'L', n_s, a, 1, 1, desc_a, b, 1, 1, desc_b, &
                   0.0_c_float, 0.0_c_float, 0, 0, 0.0_c_float, m_q, nz_q, &
                   w, -1.0_c_float, z, 1, 1, desc_a, work_c, lwork_s, rwork_c, &
                   lrwork_s, iwork, liwork_s, ifail, iclustr, gap_s, iinfo)
    else
      call pcheevd('V', 'L', n_s, a, 1, 1, desc_a, w, z, 1, 1, desc_a, &
                   work_c, lwork_s, rwork_c, lrwork_s, iwork, liwork_s, iinfo)
    end if
    info = int(iinfo, c_int)
  end subroutine scalapack_solve_c32

  subroutine scalapack_grid_exit() bind(C, name="scalapack_grid_exit")
    call blacs_gridexit(ictxt)
  end subroutine scalapack_grid_exit

end module scalapack_wrapper_mod
