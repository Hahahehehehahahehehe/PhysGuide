#include <finite_element/finite_element_constraint.h>
#include <uipc/builtin/attribute_name.h>

namespace uipc::backend::cuda
{
class SoftPositionConstraint final : public FiniteElementConstraint
{
    static constexpr U64 SoftPositionConstraintUID = 14ull;

  public:
    using FiniteElementConstraint::FiniteElementConstraint;

    vector<IndexT> h_z_vertices;
    vector<Float> h_z_weights;
    muda::DeviceBuffer<IndexT> z_vertices;
    muda::DeviceBuffer<Float> z_weights;
    muda::DeviceBuffer<Float> z_error;
    Float z_target=0;
    static constexpr Float z_K=1e7; // Physical N/m; scaled by native dt^2.

    void compute_z_error(const FiniteElementAnimator::BaseInfo& info)
    {
        if(h_z_vertices.empty()) return;
        muda::ParallelFor().apply(1,[ids=z_vertices.viewer(),ws=z_weights.viewer(),
            xs=info.xs().viewer(),prev=info.x_prevs().viewer(),
            result=z_error.viewer(),n=(int)h_z_vertices.size(),target=z_target,
            ratio=info.substep_ratio()] __device__(int) mutable {
            Float current=0,previous=0;
            for(int j=0;j<n;++j){current+=ws(j)*xs(ids(j))[2];previous+=ws(j)*prev(ids(j))[2];}
            result(0)= current-((1-ratio)*previous+ratio*target);
        });
    }

    vector<IndexT>  h_constrained_vertices;
    vector<Vector3> h_aim_positions;
    vector<Float>   h_strength_ratios;

    muda::DeviceBuffer<IndexT>  constrained_vertices;
    muda::DeviceBuffer<Vector3> aim_positions;
    muda::DeviceBuffer<Float>   strength_ratios;

    void do_build(BuildInfo& info) override {}

    U64 get_uid() const noexcept override { return SoftPositionConstraintUID; }

    void do_init(FiniteElementAnimator::FilteredInfo& info) override
    {
        auto count = info.anim_vertex_count();

        // reserve memory
        h_constrained_vertices.reserve(count);
        h_aim_positions.reserve(count);
        h_strength_ratios.reserve(count);
        constrained_vertices.reserve(count);
        aim_positions.reserve(count);
        strength_ratios.reserve(count);

        do_step(info);  // do the same thing as do_step
    }

    void do_step(FiniteElementAnimator::FilteredInfo& info) override
    {
        using ForEachInfo = FiniteElementMethod::ForEachInfo;

        auto geo_slots = world().scene().geometries();

        // clear
        h_constrained_vertices.clear();
        h_z_vertices.clear();h_z_weights.clear();
        h_aim_positions.clear();
        h_strength_ratios.clear();

        IndexT current_vertex_offset = 0;
        info.for_each(
            geo_slots,
            [&](geometry::SimplicialComplex& sc)
            {
                auto vertex_offset =
                    sc.meta().find<IndexT>(builtin::backend_fem_vertex_offset);
                current_vertex_offset = vertex_offset->view().front();

                auto is_constrained = sc.vertices().find<IndexT>(builtin::is_constrained);
                auto aim_pos = sc.vertices().find<Vector3>(builtin::aim_position);
                auto strength_ratio = sc.vertices().find<Float>("strength_ratio");

                return zip(is_constrained->view(),
                           aim_pos->view(),
                           strength_ratio->view());
            },
            [&](const ForEachInfo& I, auto&& values)
            {
                auto vI = I.local_index() + current_vertex_offset;

                auto&& [is_constrained, aim_pos, strength] = values;

                if(is_constrained==2)
                {
                    UIPC_ASSERT(strength>0,"COM-Z weights must be positive");
                    if(!h_z_vertices.empty())UIPC_ASSERT(std::abs(aim_pos[2]-z_target)<1e-12,"One COM-Z group expected");
                    z_target=aim_pos[2];h_z_vertices.push_back(vI);h_z_weights.push_back(strength);
                }
                else if(is_constrained)
                {
                    h_constrained_vertices.push_back(vI);
                    h_aim_positions.push_back(aim_pos);
                    h_strength_ratios.push_back(strength);
                }
            });

        if(!h_z_vertices.empty())
        {
            Float total=0;for(auto w:h_z_weights)total+=w;
            UIPC_ASSERT(std::abs(total-1)<1e-9,"COM-Z weights must sum to one");
        }
        z_error.resize(1);z_vertices.resize(h_z_vertices.size());z_weights.resize(h_z_weights.size());
        z_vertices.view().copy_from(h_z_vertices.data());z_weights.view().copy_from(h_z_weights.data());
        constrained_vertices.resize(h_constrained_vertices.size());
        constrained_vertices.view().copy_from(h_constrained_vertices.data());

        aim_positions.resize(h_aim_positions.size());
        aim_positions.view().copy_from(h_aim_positions.data());

        strength_ratios.resize(h_strength_ratios.size());
        strength_ratios.view().copy_from(h_strength_ratios.data());
    }

    void do_report_extent(FiniteElementAnimator::ReportExtentInfo& info) override
    {
        info.energy_count(h_constrained_vertices.size()+(h_z_vertices.empty()?0:1));
        info.gradient_segment_count(h_constrained_vertices.size()+h_z_vertices.size());
        info.hessian_block_count(h_constrained_vertices.size()+h_z_vertices.size()*h_z_vertices.size());
    }

    void do_compute_energy(FiniteElementAnimator::ComputeEnergyInfo& info) override
    {
        compute_z_error(info);
        if(!h_z_vertices.empty())
        {
            muda::ParallelFor().apply(1,[e=z_error.viewer(),energies=info.energies().viewer(),
                offset=(int)h_constrained_vertices.size(),k=z_K*world().scene().info()["dt"].get<Float>()*world().scene().info()["dt"].get<Float>()] __device__(int) mutable {
                energies(offset)=0.5*k*e(0)*e(0);
            });
        }
        using namespace muda;

        ParallelFor()
            .file_line(__FILE__, __LINE__)
            .apply(constrained_vertices.size(),
                   [substep_ratio = info.substep_ratio(),
                    indices = constrained_vertices.viewer().name("indices"),
                    xs      = info.xs().viewer().name("xs"),
                    x_prevs = info.x_prevs().viewer().name("x_prevs"),
                    aim_positions = aim_positions.viewer().name("aim_positions"),
                    strength_ratio = strength_ratios.viewer().name("strength_ratio"),
                    masses   = info.masses().viewer().name("masses"),
                    energies = info.energies().viewer().name("energies"),
                    is_fixed = info.is_fixed().viewer().name("is_fixed")] __device__(int I)
                   {
                       auto  i = indices(I);
                       auto& E = energies(I);

                       if(is_fixed(i))
                       {
                           E = 0.0;
                       }
                       else
                       {
                           Vector3 x      = xs(i);
                           Vector3 x_prev = x_prevs(i);
                           Vector3 aim_x = lerp(x_prev, aim_positions(I), substep_ratio);
                           Float   m  = masses(i);
                           Float   s  = strength_ratio(I);
                           Vector3 dx = x - aim_x;

                           E = 0.5 * s * m * dx.dot(dx);
                       }
                   });
    }

    void do_compute_gradient_hessian(FiniteElementAnimator::ComputeGradientHessianInfo& info) override
    {
        compute_z_error(info);
        if(!h_z_vertices.empty())
        {
            const int n=(int)h_z_vertices.size(),offset=(int)h_constrained_vertices.size();
            const Float dt=world().scene().info()["dt"].get<Float>();
            const Float k=z_K*dt*dt;
            muda::ParallelFor().apply(n,[ids=z_vertices.viewer(),ws=z_weights.viewer(),e=z_error.viewer(),
                g=info.gradients().viewer(),offset,k] __device__(int j) mutable {
                Vector3 G=Vector3::Zero();G[2]=k*ws(j)*e(0);g(offset+j).write(ids(j),G);
            });
            muda::ParallelFor().apply(n*n,[ids=z_vertices.viewer(),ws=z_weights.viewer(),
                h=info.hessians().viewer(),offset,n,k] __device__(int I) mutable {
                int i=I/n,j=I%n;Matrix3x3 H=Matrix3x3::Zero();H(2,2)=k*ws(i)*ws(j);
                h(offset+I).write(ids(i),ids(j),H);
            });
        }
        using namespace muda;

        ParallelFor()
            .file_line(__FILE__, __LINE__)
            .apply(constrained_vertices.size(),
                   [substep_ratio = info.substep_ratio(),
                    indices = constrained_vertices.viewer().name("indices"),
                    xs      = info.xs().viewer().name("xs"),
                    x_prevs = info.x_prevs().viewer().name("x_prevs"),
                    aim_positions = aim_positions.viewer().name("aim_positions"),
                    strength_ratio = strength_ratios.viewer().name("strength_ratio"),
                    masses    = info.masses().viewer().name("masses"),
                    gradients = info.gradients().viewer().name("gradients"),
                    hessians  = info.hessians().viewer().name("hessians"),
                    is_fixed = info.is_fixed().viewer().name("is_fixed")] __device__(int I) mutable
                   {
                       auto      i = indices(I);
                       Vector3   G;
                       Matrix3x3 H;
                       if(is_fixed(i))
                       {
                           G = Vector3::Zero();
                           H = Matrix3x3::Zero();
                       }
                       else
                       {
                           Vector3 x      = xs(i);
                           Vector3 x_prev = x_prevs(i);
                           Vector3 aim_x = lerp(x_prev, aim_positions(I), substep_ratio);
                           Float   m  = masses(i);
                           Float   s  = strength_ratio(I);
                           Vector3 dx = x - aim_x;

                           G = s * m * dx;
                           H = s * m * Matrix3x3::Identity();
                       }

                       gradients(I).write(i, G);
                       hessians(I).write(i, i, H);
                   });
    }
};

REGISTER_SIM_SYSTEM(SoftPositionConstraint);
}  // namespace uipc::backend::cuda

extern "C" __attribute__((visibility("default"))) double univtac_com_z_lock_stiffness(){return 1e7;}
